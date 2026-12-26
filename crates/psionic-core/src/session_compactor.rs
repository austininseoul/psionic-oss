//! Idle session JSONL compactor and log pruner.
//!
//! Compacts idle `.jsonl` transcript files into zstd-compressed `.jsonl.zst` archives after
//! stripping dead `thinking.thinkingSignature` cryptographic payloads from finalized assistant
//! turns. Preserves all messages, tool calls, tool results, thinking text, timestamps, and
//! session headers with verified line-count parity before replacing the raw file.

use crate::error::Result;
use serde_json::Value;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Default idle age before an untouched `.jsonl` session is compacted (24 hours).
pub const DEFAULT_IDLE_AFTER_MS: i64 = 24 * 60 * 60 * 1000;
/// Default max age for session `.log` files before pruning (7 days).
pub const DEFAULT_LOG_MAX_AGE_MS: i64 = 7 * 24 * 60 * 60 * 1000;
/// Default max age for orphan `.jsonl.*.tmp` files before pruning (24 hours).
pub const DEFAULT_TMP_MAX_AGE_MS: i64 = 24 * 60 * 60 * 1000;
/// Default zstd compression level (good balance of speed and ~10x text compression ratio).
pub const DEFAULT_ZSTD_LEVEL: i32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPolicy {
    pub idle_after_ms: i64,
    pub log_max_age_ms: i64,
    pub tmp_max_age_ms: i64,
    pub zstd_level: i32,
    pub strip_thinking_signatures: bool,
    pub min_bytes_to_compact: u64,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            idle_after_ms: DEFAULT_IDLE_AFTER_MS,
            log_max_age_ms: DEFAULT_LOG_MAX_AGE_MS,
            tmp_max_age_ms: DEFAULT_TMP_MAX_AGE_MS,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            strip_thinking_signatures: true,
            min_bytes_to_compact: 16 * 1024,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactFileStats {
    pub lines_total: usize,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub signature_bytes_stripped: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionReport {
    pub files_compacted: usize,
    pub logs_pruned: usize,
    pub tmps_pruned: usize,
    pub raw_bytes_before: u64,
    pub compressed_bytes_after: u64,
    pub bytes_freed_from_logs_and_tmps: u64,
    pub signature_bytes_stripped: u64,
    pub compacted_archives: Vec<PathBuf>,
}

/// Strip dead `thinkingSignature` fields from a single JSONL transcript line.
///
/// Fast-paths lines that do not contain the literal substring `thinkingSignature` so unchanged
/// lines incur zero JSON parse/re-serialize cost.
pub fn strip_thinking_signature_line(line: &[u8]) -> (Vec<u8>, u64) {
    if !contains_subslice(line, b"thinkingSignature") {
        return (line.to_vec(), 0);
    }
    let Ok(mut val) = serde_json::from_slice::<Value>(line) else {
        return (line.to_vec(), 0);
    };
    let mut stripped_bytes = 0u64;
    if let Some(content) = val
        .get_mut("message")
        .and_then(|m| m.get_mut("content"))
        .and_then(Value::as_array_mut)
    {
        for block in content.iter_mut() {
            let Some(obj) = block.as_object_mut() else {
                continue;
            };
            if obj.get("type").and_then(Value::as_str) == Some("thinking")
                && let Some(sig) = obj.shift_remove("thinkingSignature")
            {
                if let Some(s) = sig.as_str() {
                    stripped_bytes = stripped_bytes.saturating_add(s.len() as u64);
                } else if let Ok(serialized) = serde_json::to_vec(&sig) {
                    stripped_bytes = stripped_bytes.saturating_add(serialized.len() as u64);
                }
            }
        }
    }
    if stripped_bytes == 0 {
        return (line.to_vec(), 0);
    }
    match serde_json::to_vec(&val) {
        Ok(out) => (out, stripped_bytes),
        Err(_) => (line.to_vec(), 0),
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn mtime_ms(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

/// Stream-compact `src` (`.jsonl`) into `dst` (`.jsonl.zst`) atomically with verification.
///
/// Verifies that the generated zstd archive decodes cleanly with exact line-count parity before
/// renaming into `dst`. Does not delete `src`.
pub fn compact_jsonl_to_zst(
    src: &Path,
    dst: &Path,
    policy: &CompactionPolicy,
) -> Result<CompactFileStats> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension(format!("zst.tmp.{}", std::process::id()));
    let mut stats = CompactFileStats::default();

    {
        let in_file = File::open(src)?;
        stats.raw_bytes = in_file.metadata()?.len();
        let mut reader = BufReader::with_capacity(64 * 1024, in_file);
        let out_file = File::create(&tmp)?;
        let mut encoder = zstd::stream::write::Encoder::new(out_file, policy.zstd_level)?;

        let mut buf = Vec::with_capacity(8192);
        loop {
            buf.clear();
            let n = reader.read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
            let trimmed = match buf.last() {
                Some(b'\n') => &buf[..buf.len() - 1],
                _ => &buf[..],
            };
            let trimmed = match trimmed.last() {
                Some(b'\r') => &trimmed[..trimmed.len() - 1],
                _ => trimmed,
            };
            if policy.strip_thinking_signatures {
                let (cleaned, stripped) = strip_thinking_signature_line(trimmed);
                stats.signature_bytes_stripped =
                    stats.signature_bytes_stripped.saturating_add(stripped);
                encoder.write_all(&cleaned)?;
            } else {
                encoder.write_all(trimmed)?;
            }
            encoder.write_all(b"\n")?;
            stats.lines_total += 1;
        }
        let mut out_file = encoder.finish()?;
        out_file.flush()?;
    }

    // Verify zstd integrity and line-count parity before atomic rename.
    let verify_file = File::open(&tmp)?;
    let compressed_bytes = verify_file.metadata()?.len();
    let decoder = zstd::stream::read::Decoder::new(verify_file)?;
    let mut verify_reader = BufReader::with_capacity(64 * 1024, decoder);
    let mut verified_lines = 0usize;
    let mut line_buf = Vec::new();
    loop {
        line_buf.clear();
        let n = verify_reader.read_until(b'\n', &mut line_buf)?;
        if n == 0 {
            break;
        }
        verified_lines += 1;
    }
    if verified_lines != stats.lines_total {
        let _ = fs::remove_file(&tmp);
        return Err(std::io::Error::other(format!(
            "compaction verification mismatch: expected {} lines, decoded {verified_lines}",
            stats.lines_total
        ))
        .into());
    }

    fs::rename(&tmp, dst)?;
    stats.compressed_bytes = compressed_bytes;
    Ok(stats)
}

fn extract_uuid_from_session_name(name: &str) -> Option<String> {
    let stem = name.strip_suffix(".jsonl")?;
    let (_, uuid) = stem.rsplit_once('_')?;
    if uuid.len() == 36 && uuid.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        Some(uuid.to_owned())
    } else {
        None
    }
}

/// Compact idle `.jsonl` session transcripts and prune stale `.log` / orphan `.tmp` files.
///
/// Active session IDs in `active_session_ids` and any file modified within `policy.idle_after_ms`
/// are never touched.
pub fn compact_idle_sessions(
    session_dirs: &[PathBuf],
    active_session_ids: &HashSet<String>,
    now_ms: i64,
    policy: &CompactionPolicy,
) -> Result<CompactionReport> {
    let mut report = CompactionReport::default();
    let idle_cutoff = now_ms.saturating_sub(policy.idle_after_ms);
    let log_cutoff = now_ms.saturating_sub(policy.log_max_age_ms);
    let tmp_cutoff = now_ms.saturating_sub(policy.tmp_max_age_ms);

    let mut stack: Vec<PathBuf> = session_dirs.to_vec();
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
                continue;
            }
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let file_mtime = mtime_ms(&meta);
            let file_len = meta.len();

            if name.ends_with(".log") && file_mtime > 0 && file_mtime < log_cutoff {
                if fs::remove_file(&path).is_ok() {
                    report.logs_pruned += 1;
                    report.bytes_freed_from_logs_and_tmps = report
                        .bytes_freed_from_logs_and_tmps
                        .saturating_add(file_len);
                }
                continue;
            }
            if name.ends_with(".tmp") && file_mtime > 0 && file_mtime < tmp_cutoff {
                if fs::remove_file(&path).is_ok() {
                    report.tmps_pruned += 1;
                    report.bytes_freed_from_logs_and_tmps = report
                        .bytes_freed_from_logs_and_tmps
                        .saturating_add(file_len);
                }
                continue;
            }
            if !name.ends_with(".jsonl") || file_len < policy.min_bytes_to_compact {
                continue;
            }
            if file_mtime <= 0 || file_mtime >= idle_cutoff {
                continue;
            }
            if let Some(sid) = extract_uuid_from_session_name(&name)
                && active_session_ids.contains(&sid)
            {
                continue;
            }

            let dst = path.with_extension("jsonl.zst");
            if dst.exists() {
                continue;
            }
            let stats = compact_jsonl_to_zst(&path, &dst, policy)?;
            fs::remove_file(&path)?;
            report.files_compacted += 1;
            report.raw_bytes_before = report.raw_bytes_before.saturating_add(stats.raw_bytes);
            report.compressed_bytes_after = report
                .compressed_bytes_after
                .saturating_add(stats.compressed_bytes);
            report.signature_bytes_stripped = report
                .signature_bytes_stripped
                .saturating_add(stats.signature_bytes_stripped);
            report.compacted_archives.push(dst);
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strips_thinking_signatures_and_achieves_high_compression_with_parity() -> anyhow::Result<()>
    {
        let dir = tempfile::tempdir()?;
        let src = dir
            .path()
            .join("2026-10-16T05-32-35-727Z_01a14332-a80f-7000-932b-42e9a59c7ff8.jsonl");
        let dst = dir
            .path()
            .join("2026-10-16T05-32-35-727Z_01a14332-a80f-7000-932b-42e9a59c7ff8.jsonl.zst");

        let mut fake_sig = String::with_capacity(4096);
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..4096 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            fake_sig.push(alphabet[((state >> 32) as usize) % alphabet.len()] as char);
        }

        let mut raw = String::new();
        raw.push_str(
            &json!({"type": "session", "id": "01a14332-a80f-7000-932b-42e9a59c7ff8", "cwd": "/repo"})
                .to_string(),
        );
        raw.push('\n');
        for i in 0..80 {
            let line = json!({
                "type": "message",
                "id": format!("m-{i}"),
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": format!("Step {i}: inspect sqlite pragmas and verify write amplification."),
                            "thinkingSignature": &fake_sig,
                        },
                        {
                            "type": "text",
                            "text": format!("Completed audit step {i} for host storage reduction."),
                        }
                    ]
                }
            });
            raw.push_str(&line.to_string());
            raw.push('\n');
        }
        fs::write(&src, &raw)?;

        let stats = compact_jsonl_to_zst(&src, &dst, &CompactionPolicy::default())?;
        assert_eq!(stats.lines_total, 81);
        assert_eq!(stats.signature_bytes_stripped, 80 * 4096);
        assert!(
            stats.raw_bytes / stats.compressed_bytes.max(1) >= 20,
            "expected >=20x ratio after stripping signatures and zstd-6, got {} -> {}",
            stats.raw_bytes,
            stats.compressed_bytes
        );

        let dec = zstd::stream::read::Decoder::new(File::open(&dst)?)?;
        let lines = BufReader::new(dec)
            .lines()
            .collect::<std::io::Result<Vec<String>>>()?;
        assert_eq!(lines.len(), 81);
        assert!(!lines[1].contains("thinkingSignature"));
        assert!(lines[1].contains("Step 0: inspect sqlite pragmas"));
        assert!(lines[1].contains("Completed audit step 0"));
        Ok(())
    }

    #[test]
    fn compact_idle_sessions_respects_active_set_and_prunes_logs_and_tmps() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let ws = dir.path().join("-Code-demo-app");
        fs::create_dir_all(&ws)?;

        let active_id = "01a14332-a80f-7000-932b-42e9a59c7ff8";
        let idle_id = "01a1589f-b876-759f-9635-c89459daa995";
        let active_path = ws.join(format!("2026-10-16T05-32-35-727Z_{active_id}.jsonl"));
        let idle_path = ws.join(format!("2026-10-16T05-32-35-727Z_{idle_id}.jsonl"));
        let log_path = ws.join("old.log");
        let tmp_path = ws.join(".orphan.jsonl.deadbeef.tmp");

        let payload =
            "{\"type\":\"message\",\"message\":{\"role\":\"user\",\"content\":\"hello\"}}\n"
                .repeat(400);
        fs::write(&active_path, &payload)?;
        fs::write(&idle_path, &payload)?;
        fs::write(&log_path, "old log data\n".repeat(100))?;
        fs::write(&tmp_path, "partial tmp\n".repeat(100))?;

        let mut active = HashSet::new();
        active.insert(active_id.to_owned());

        let future_now = 4_000_000_000_000i64;
        let report = compact_idle_sessions(
            std::slice::from_ref(&dir.path().to_path_buf()),
            &active,
            future_now,
            &CompactionPolicy::default(),
        )?;

        assert_eq!(report.files_compacted, 1);
        assert_eq!(report.logs_pruned, 1);
        assert_eq!(report.tmps_pruned, 1);
        assert!(active_path.exists());
        assert!(!idle_path.exists());
        assert!(idle_path.with_extension("jsonl.zst").exists());
        assert!(!log_path.exists());
        assert!(!tmp_path.exists());
        Ok(())
    }
}
