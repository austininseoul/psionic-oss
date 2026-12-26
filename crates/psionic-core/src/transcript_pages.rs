//! Paging reader over a transcript chain: older entries by cursor or anchor, newest page first.

use crate::error::Result;
use crate::transcript_chain::{
    self, Access, ByteSource, Chain, FileSource, OFFSET_MASK, encode_cursor, entry_id,
    read_line_capped,
};
use crate::transcript_text::{mtime_ms, parse_iso_ms, text_of};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::File;
use std::io::BufRead;
use std::path::{Path, PathBuf};

/// Older-page reader caps matching `server/olderPages.ts`.
const PAGE_BLOCK_BYTES: usize = 2 * 1024 * 1024;

const PAGE_ENTRIES: usize = 200;

const PAGE_BYTES_MAX: usize = 24 * 1024 * 1024;

const PAGE_ENTRIES_HARD: usize = 2000;

const LINE_BYTES_MAX: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TranscriptTool {
    pub name: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TranscriptMessage {
    pub ts: i64,
    pub role: String,
    pub author: String,
    pub said: bool,
    pub text: String,
    pub tools: Vec<TranscriptTool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TranscriptPage {
    pub title: String,
    pub messages: Vec<TranscriptMessage>,
    pub cursor: u64,
    pub more: bool,
}

/// Find the newest session file for `session_id` across `session_dirs` (dual-home).
pub fn find_session_file(session_dirs: &[PathBuf], session_id: &str) -> Option<PathBuf> {
    if !(8..=64).contains(&session_id.len())
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return None;
    }
    let suffix = format!("_{session_id}.jsonl");
    let mut best: Option<(PathBuf, i64)> = None;
    for dir in session_dirs {
        let Ok(folders) = std::fs::read_dir(dir) else {
            continue;
        };
        for folder in folders.flatten() {
            let Ok(entries) = std::fs::read_dir(folder.path()) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(name) = entry.file_name().into_string() else {
                    continue;
                };
                if !name.ends_with(&suffix) {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let m = mtime_ms(&meta);
                if best.as_ref().is_none_or(|(_, bm)| m > *bm) {
                    best = Some((path, m));
                }
            }
        }
    }
    best.map(|(p, _)| p)
}

fn line_begins_turn(line: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&line[..line.len().min(400)]);
    (head.starts_with(r#"{"type":"message""#) && head.contains(r#""role":"user""#))
        || (head.starts_with(r#"{"type":"custom_message""#)
            && head.contains(r#""customType":"collab-prompt""#))
}

fn line_counts_as_message(line: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&line[..line.len().min(400)]);
    if head.starts_with(r#"{"type":"message""#) {
        head.contains(r#""role":"user""#) || head.contains(r#""role":"assistant""#)
    } else {
        head.starts_with(r#"{"type":"custom_message""#)
            || head.starts_with(r#"{"type":"compaction""#)
    }
}

/// The last start of `needle` in `hay` at or before `upto`.
fn rfind_bytes(hay: &[u8], needle: &[u8], upto: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    let last = upto.min(hay.len() - needle.len());
    (0..=last).rev().find(|&i| hay[i..].starts_with(needle))
}

/// `len` bytes of `f` from `pos` (fewer at the file's end).
fn read_at(f: &mut dyn ByteSource, pos: u64, len: usize) -> Result<Vec<u8>> {
    Ok(f.read_at(pos, len)?)
}

fn is_entry_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Byte offset and matched id of the line holding the oldest of the entries `ids`, searched
/// backwards from `size` (`server/olderPages.ts` `lineOfEntry`). A line holds an entry when its
/// top-level id is the entry's (the runtime puts a `custom_message`'s after its content; nested
/// ids are never taken).
fn line_of_entry(f: &mut dyn ByteSource, size: u64, ids: &[&str]) -> Result<Option<(u64, String)>> {
    let needles: Vec<(&str, Vec<u8>)> = ids
        .iter()
        .filter(|id| is_entry_id(id))
        .map(|id| (*id, format!(r#""id":"{id}""#).into_bytes()))
        .collect();
    if needles.is_empty() {
        return Ok(None);
    }
    let mut end = size;
    let mut carry: Vec<u8> = Vec::new();
    while end > 0 {
        let start = end.saturating_sub(PAGE_BLOCK_BYTES as u64);
        let mut block = read_at(
            f,
            start,
            usize::try_from(end - start).unwrap_or(PAGE_BLOCK_BYTES),
        )?;
        block.extend_from_slice(&carry);
        let first = if start == 0 {
            0
        } else {
            block.iter().position(|&b| b == b'\n').map_or(0, |p| p + 1)
        };
        let mut best: Option<(u64, &str)> = None;
        for (id, needle) in &needles {
            let mut at = rfind_bytes(&block, needle, block.len());
            while let Some(a) = at.filter(|&a| a >= first) {
                let line_start = block[..a]
                    .iter()
                    .rposition(|&b| b == b'\n')
                    .map_or(0, |p| p + 1);
                let line_end = block[a..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(block.len(), |p| a + p);
                if entry_id(&block[line_start..line_end]) == Some(*id) {
                    let offset = start + line_start as u64;
                    if best.is_none_or(|(b, _)| offset < b) {
                        best = Some((offset, *id));
                    }
                    break;
                }
                at = if a == 0 {
                    None
                } else {
                    rfind_bytes(&block, needle, a - 1)
                };
            }
        }
        if let Some((offset, id)) = best {
            return Ok(Some((offset, id.to_owned())));
        }
        carry = if first > 0 {
            block[..first].to_vec()
        } else {
            block
        };
        if carry.len() > LINE_BYTES_MAX {
            carry = Vec::new();
        }
        end = start;
    }
    Ok(None)
}

/// Whether an indexed store runtime started the file: its session header names it as the runtime.
fn started_by_store_runtime(f: &mut dyn ByteSource, size: u64) -> Result<bool> {
    let head = read_at(
        f,
        0,
        usize::try_from(size.min(64 * 1024)).unwrap_or(64 * 1024),
    )?;
    for line in head.split(|&b| b == b'\n') {
        if !line.starts_with(br#"{"type":"session""#) {
            continue;
        }
        return Ok(serde_json::from_slice::<Value>(line)
            .ok()
            .and_then(|v| {
                v.get("runtime")
                    .and_then(|r| r.get("name"))
                    .and_then(Value::as_str)
                    .map(crate::legacy::is_legacy_runtime)
            })
            .unwrap_or(false));
    }
    Ok(false)
}

/// Where the part of the file the agent no longer holds ends: the line of the newest
/// compaction's first kept entry (or the compaction's own line), and whether the store runtime wrote
/// that compaction (`m-<hex>` id). `None` when the file has no compaction.
fn line_of_last_compaction(f: &mut dyn ByteSource, size: u64) -> Result<Option<(u64, bool)>> {
    const NEEDLE: &[u8] = br#"{"type":"compaction""#;
    let mut end = size;
    let mut carry: Vec<u8> = Vec::new();
    while end > 0 {
        let start = end.saturating_sub(PAGE_BLOCK_BYTES as u64);
        let mut block = read_at(
            f,
            start,
            usize::try_from(end - start).unwrap_or(PAGE_BLOCK_BYTES),
        )?;
        block.extend_from_slice(&carry);
        let first = if start == 0 {
            0
        } else {
            block.iter().position(|&b| b == b'\n').map_or(0, |p| p + 1)
        };
        let mut at = rfind_bytes(&block, NEEDLE, block.len());
        while let Some(a) = at.filter(|&a| a >= first) {
            let line_start = if a > 0 {
                block[a - 1] == b'\n'
            } else {
                start == 0 || first > 0
            };
            if line_start {
                let offset = start + a as u64;
                let whole = match block[a..].iter().position(|&b| b == b'\n') {
                    Some(nl) => block[a..a + nl].to_vec(),
                    None => {
                        let rest = usize::try_from(size - offset).unwrap_or(LINE_BYTES_MAX);
                        let mut line = read_at(f, offset, rest.min(LINE_BYTES_MAX))?;
                        if let Some(nl) = line.iter().position(|&b| b == b'\n') {
                            line.truncate(nl);
                        }
                        line
                    }
                };
                let parsed = serde_json::from_slice::<Value>(&whole).ok();
                let by_store_runtime = parsed
                    .as_ref()
                    .and_then(|v| v.get("id").and_then(Value::as_str))
                    .and_then(|id| id.strip_prefix("m-"))
                    .is_some_and(|hex| {
                        !hex.is_empty()
                            && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                    });
                let kept_at = match parsed
                    .as_ref()
                    .and_then(|v| v.get("firstKeptEntryId").and_then(Value::as_str))
                {
                    Some(kept) => line_of_entry(f, offset, &[kept])?.map(|(line, _)| line),
                    None => None,
                };
                return Ok(Some((kept_at.unwrap_or(offset), by_store_runtime)));
            }
            at = if a == 0 {
                None
            } else {
                rfind_bytes(&block, NEEDLE, a - 1)
            };
        }
        carry = if first > 0 {
            block[..first].to_vec()
        } else {
            block
        };
        if carry.len() > LINE_BYTES_MAX {
            carry = Vec::new();
        }
        end = start;
    }
    Ok(None)
}

/// Store-backed runtimes name messages `e<seq>` (store sequence numbers), never a file id.
fn is_store_id(id: &str) -> bool {
    id.strip_prefix('e')
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

/// Outcome of locating a `BeforeIds` anchor in the active session file.
enum LineBefore {
    Found(u64, OlderAnchor),
    /// The window begins at `e1` of an uncompacted store, so there are no older entries
    /// before it; callers must not fall through to later file ids or archives.
    AtStartOfStore,
    NotFound,
}

/// Where the first page before the messages `ids` ends (`server/olderPages.ts` `lineBefore`).
///
/// A store-backed session window starts with store ids (`e<seq>`) from its welcome
/// snapshot, followed by streamed `live-<n>` replies and live collab prompts carrying file ids
/// (`m-<hex>`). Checking `ids[0]` (rather than requiring every id in `ids` to be `e<seq>`) keeps
/// a later `m-<hex>` entry from anchoring mid-window and replaying earlier turns; on an
/// uncompacted file, only `ids[0] == "e1"` is known to be the start (a trimmed `e<N>` window falls
/// back to the non-store path so older history is not hidden).
fn line_before(f: &mut dyn ByteSource, size: u64, ids: &[&str]) -> Result<LineBefore> {
    let Some(&first) = ids.first() else {
        return Ok(LineBefore::NotFound);
    };
    // A window that mixes store ids with file or live ids takes the store path only when it begins
    // at `e1` (the store's first row); otherwise it is located by the ids it holds, as the line did,
    // so a compaction or an legacy-started file never hides the rows between the anchor and the window.
    if is_store_id(first) && (first == "e1" || ids.iter().all(|id| is_store_id(id))) {
        if started_by_store_runtime(f, size)? {
            if let Some((line, _)) = line_of_last_compaction(f, size)? {
                return Ok(LineBefore::Found(line, OlderAnchor::Compaction));
            }
            if first == "e1" {
                return Ok(LineBefore::AtStartOfStore);
            }
            return Ok(match line_of_entry(f, size, ids)? {
                Some((line, matched)) => LineBefore::Found(line, OlderAnchor::EntryId(matched)),
                None => LineBefore::NotFound,
            });
        }
        let compaction = line_of_last_compaction(f, size)?;
        if let Some((line, true)) = compaction {
            return Ok(LineBefore::Found(line, OlderAnchor::Compaction));
        }
        // An legacy-started file whose entry id happens to match `e<digits>` (e.g. `e1234567`):
        // look up `ids[0]` itself first without jumping to a later `m-<hex>` id, then fall back
        // to an omp compaction when present.
        if let Some((line, matched)) = line_of_entry(f, size, &[first])? {
            return Ok(LineBefore::Found(line, OlderAnchor::EntryId(matched)));
        }
        return Ok(match compaction {
            Some((line, _)) => LineBefore::Found(line, OlderAnchor::Compaction),
            None => LineBefore::NotFound,
        });
    }
    Ok(match line_of_entry(f, size, ids)? {
        Some((line, matched)) => LineBefore::Found(line, OlderAnchor::EntryId(matched)),
        None => LineBefore::NotFound,
    })
}

/// What a request for older messages names (`server/olderPages.ts` `OlderAsk`).
#[derive(Debug, Clone, Copy)]
pub enum OlderAsk<'a> {
    /// The page before this byte offset.
    Cursor(u64),
    /// The page before the oldest of these entry ids the file has (a chat's first ask).
    BeforeIds(&'a [&'a str]),
}

/// How an [`OlderAsk`] was anchored in the session file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OlderAnchor {
    /// Anchored before a specific entry id from `OlderAsk::BeforeIds` (earliest offset match).
    EntryId(String),
    /// Anchored before the newest compaction's `firstKeptEntryId` for a store-backed window.
    Compaction,
    /// Anchored by an explicit byte-offset cursor (`OlderAsk::Cursor`).
    Cursor,
}

/// One page of a session file's raw entries, oldest first, for folding by the chat's transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct OlderEntries {
    pub entries: Vec<Value>,
    /// Where this page starts in the file: the next request's cursor.
    pub cursor: u64,
    /// False once the page starts at the file's first entry.
    pub more: bool,
}

/// The page of `file` before `ask` (`server/olderPages.ts` `readOlderPage`, minus the folding):
/// `None` when the file is missing or a first request names no entry the file has.
///
/// A rotated transcript ([`Chain`]) pages on into its archived segments, newest first: a page that reaches the start
/// of one file with nothing in it goes straight on into the file before; one that has entries hands back a cursor at
/// the end of the file before. Entries an archive holds that the file after it starts with copies of (the entries a
/// compaction kept, which the reader already has from that file) are left out.
pub fn read_older_entries(file: &Path, ask: OlderAsk<'_>) -> Result<Option<OlderEntries>> {
    Ok(read_older_entries_with_anchor(file, ask)?.map(|(page, _)| page))
}

/// Like [`read_older_entries`], also reporting which [`OlderAnchor`] positioned the page.
pub fn read_older_entries_with_anchor(
    file: &Path,
    ask: OlderAsk<'_>,
) -> Result<Option<(OlderEntries, OlderAnchor)>> {
    let chain = match Chain::open(file) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let (mut at, mut before, anchor) = match ask {
        OlderAsk::Cursor(c) => {
            let (at, before) = chain.resolve_cursor(c);
            (at, before, OlderAnchor::Cursor)
        }
        OlderAsk::BeforeIds(ids) => match locate_before_ids(&chain, ids)? {
            Some(found) => found,
            None => return Ok(None),
        },
    };
    loop {
        let link = &chain.links[at];
        let page = match chain.source(at, Access::MayIndex) {
            Ok(Some(mut src)) => {
                let size = src.size();
                scan_page_lines(src.as_mut(), before.min(size))
            }
            // No index for this archive (no room for one): the page comes from one streaming pass.
            Ok(None) => chain
                .lines(at)
                .map_err(crate::error::Error::from)
                .and_then(|lines| stream_page_lines(lines, before)),
            Err(e) => Err(e),
        };
        let (lines, start) = match page {
            Ok(page) => page,
            Err(e) if link.archived && at > 0 => {
                transcript_chain::log_once(&link.path, &format!("unreadable ({e})"));
                at -= 1;
                before = u64::MAX;
                continue;
            }
            Err(e) => return Err(e),
        };
        let copied = chain.copied_into_next(at);
        let entries: Vec<Value> = lines
            .into_iter()
            .rev()
            .filter(|raw| {
                raw.len() <= LINE_BYTES_MAX
                    && raw.first() == Some(&b'{')
                    && !raw.starts_with(br#"{"type":"title""#)
                    && !raw.starts_with(br#"{"type":"session""#)
                    && !entry_id(raw).is_some_and(|id| copied.contains(id))
            })
            .filter_map(|raw| serde_json::from_slice::<Value>(&raw).ok())
            .collect();
        if start > 0 || at == 0 {
            return Ok(Some((
                OlderEntries {
                    entries,
                    cursor: encode_cursor(link.segment, start),
                    more: start > 0,
                },
                anchor,
            )));
        }
        if !entries.is_empty() {
            return Ok(Some((
                OlderEntries {
                    entries,
                    cursor: encode_cursor(chain.links[at - 1].segment, OFFSET_MASK),
                    more: true,
                },
                anchor,
            )));
        }
        at -= 1;
        before = u64::MAX;
    }
}

/// Where the first page before the chat's first messages `ids` ends: in the active file (`line_before`), else (they
/// predate a rotation that happened while the chat was open) in the newest archive holding one of them (streamed).
fn locate_before_ids(chain: &Chain, ids: &[&str]) -> Result<Option<(usize, u64, OlderAnchor)>> {
    let active = chain.active();
    if let Some(mut src) = chain.source(active, Access::Existing)? {
        let size = src.size();
        match line_before(src.as_mut(), size, ids)? {
            LineBefore::Found(line, anchor) => return Ok(Some((active, line, anchor))),
            LineBefore::AtStartOfStore => return Ok(None),
            LineBefore::NotFound => {}
        }
    }
    Ok((0..active).rev().find_map(|at| {
        chain
            .find_entry_with_id(at, ids)
            .map(|(line, matched)| (at, line, OlderAnchor::EntryId(matched)))
    }))
}

/// [`scan_page_lines`] by one forward pass over a stream (an archive without an index): the lines before `before`,
/// holding only what a page can take (its byte and entry hard limits), newest first; and where the page starts.
fn stream_page_lines(mut reader: Box<dyn BufRead>, before: u64) -> Result<(Vec<Vec<u8>>, u64)> {
    struct Held {
        at: u64,
        line: Vec<u8>,
        counts: bool,
    }
    let mut held: std::collections::VecDeque<Held> = std::collections::VecDeque::new();
    let (mut bytes, mut counted) = (0usize, 0usize);
    let mut raw = Vec::new();
    let mut at = 0u64;
    while at < before {
        let read = read_line_capped(&mut reader, &mut raw, LINE_BYTES_MAX)?;
        if read.consumed == 0 {
            break;
        }
        let line_at = at;
        at += read.consumed as u64;
        if read.overlong {
            continue;
        }
        while matches!(raw.last(), Some(b'\n')) {
            raw.pop();
        }
        if raw.is_empty() {
            continue;
        }
        let counts = line_counts_as_message(&raw);
        bytes += raw.len();
        counted += usize::from(counts);
        held.push_back(Held {
            at: line_at,
            line: std::mem::take(&mut raw),
            counts,
        });
        // The oldest line goes once the newer ones alone reach a page's hard limits: no page can reach it.
        while let Some(front) = held.front()
            && held.len() > 1
            && (bytes - front.line.len() >= PAGE_BYTES_MAX * 2
                || counted - usize::from(front.counts) >= PAGE_ENTRIES_HARD)
        {
            bytes -= front.line.len();
            counted -= usize::from(front.counts);
            held.pop_front();
        }
    }
    let reached_start = held.front().is_none_or(|h| h.at == 0);
    let (mut bytes, mut counted) = (0usize, 0usize);
    let mut lines = Vec::new();
    let mut start = before.min(at);
    let mut full = false;
    while let Some(h) = held.pop_back() {
        bytes += h.line.len();
        counted += usize::from(h.counts);
        start = h.at;
        full = ((counted >= PAGE_ENTRIES || bytes >= PAGE_BYTES_MAX) && line_begins_turn(&h.line))
            || bytes >= PAGE_BYTES_MAX * 2
            || counted >= PAGE_ENTRIES_HARD;
        lines.push(h.line);
        if full {
            break;
        }
    }
    if !full && reached_start {
        start = 0;
    }
    Ok((lines, start))
}

/// Whole lines of `f` before byte `before`, newest first, until a page is full; and where the
/// page starts.
fn scan_page_lines(f: &mut dyn ByteSource, before: u64) -> Result<(Vec<Vec<u8>>, u64)> {
    let mut lines: Vec<Vec<u8>> = Vec::new();
    let mut end = before;
    let mut carry: Vec<u8> = Vec::new();
    let mut bytes = 0usize;
    let mut counted = 0usize;
    let mut start = before;
    let mut full = false;

    while end > 0 && !full {
        let from = end.saturating_sub(PAGE_BLOCK_BYTES as u64);
        let len = usize::try_from(end - from).unwrap_or(PAGE_BLOCK_BYTES);
        let mut block = f.read_at(from, len)?;
        if block.len() != len {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        block.extend_from_slice(&carry);

        let first_nl = block.iter().position(|&b| b == b'\n');
        if from > 0 && first_nl.is_none() {
            carry = if block.len() > LINE_BYTES_MAX {
                Vec::new()
            } else {
                block
            };
            end = from;
            continue;
        }
        let first = if from == 0 {
            0
        } else {
            first_nl.map_or(0, |p| p + 1)
        };
        let mut line_end = block.len();
        if line_end > 0 && block[line_end - 1] == b'\n' {
            line_end -= 1;
        }
        while line_end > first {
            let line_start = block[first..line_end]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(first, |p| first + p + 1);
            let slice = &block[line_start..line_end];
            if !slice.is_empty() {
                bytes += slice.len();
                if line_counts_as_message(slice) {
                    counted += 1;
                }
                lines.push(slice.to_vec());
                start = from + line_start as u64;
                if (counted >= PAGE_ENTRIES || bytes >= PAGE_BYTES_MAX) && line_begins_turn(slice) {
                    full = true;
                }
                if bytes >= PAGE_BYTES_MAX * 2 || counted >= PAGE_ENTRIES_HARD {
                    full = true;
                }
                if full {
                    break;
                }
            }
            if line_start == 0 {
                break;
            }
            line_end = line_start - 1;
        }
        if full {
            break;
        }
        carry = if first > 0 && first <= LINE_BYTES_MAX {
            block[..first].to_vec()
        } else {
            Vec::new()
        };
        if from == 0 {
            start = 0;
        }
        end = from;
    }
    Ok((lines, start))
}

/// Read one bounded page backwards from `cursor` (or EOF when `None`) in `file`.
pub fn read_transcript_page(
    file: &Path,
    title_hint: &str,
    cursor: Option<u64>,
) -> Result<Option<TranscriptPage>> {
    let mut f = match File::open(file) {
        Ok(f) => FileSource::from_file(f)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let size = f.size();
    let (lines, start) = scan_page_lines(&mut f, cursor.map_or(size, |c| c.min(size)))?;

    let mut title = title_hint.to_owned();
    let mut messages = Vec::new();
    for raw in lines.into_iter().rev() {
        if raw.len() > LINE_BYTES_MAX || raw.first() != Some(&b'{') {
            continue;
        }
        let Ok(v) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        let entry_type = v.get("type").and_then(Value::as_str).unwrap_or("");
        match entry_type {
            "title" | "title_change" => {
                if title.is_empty()
                    && let Some(t) = v.get("title").and_then(Value::as_str)
                {
                    title = t.to_owned();
                }
            }
            "custom_message"
                if v.get("customType").and_then(Value::as_str) == Some("collab-prompt") =>
            {
                let text = text_of(v.get("content"));
                let ts = v
                    .get("timestamp")
                    .and_then(Value::as_str)
                    .and_then(parse_iso_ms)
                    .unwrap_or(0);
                if !text.trim().is_empty() {
                    messages.push(TranscriptMessage {
                        ts,
                        role: "user".to_owned(),
                        author: "user".to_owned(),
                        said: false,
                        text,
                        tools: Vec::new(),
                    });
                }
            }
            "message" => {
                let Some(msg) = v.get("message").and_then(Value::as_object) else {
                    continue;
                };
                let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
                let ts = v
                    .get("timestamp")
                    .and_then(Value::as_str)
                    .and_then(parse_iso_ms)
                    .unwrap_or(0);
                match role {
                    "user" => {
                        let text = text_of(msg.get("content"));
                        if !text.trim().is_empty() {
                            messages.push(TranscriptMessage {
                                ts,
                                role: "user".to_owned(),
                                author: "user".to_owned(),
                                said: false,
                                text,
                                tools: Vec::new(),
                            });
                        }
                    }
                    "assistant" => {
                        let mut text = text_of(msg.get("content"));
                        let mut said = false;
                        let mut tools = Vec::new();
                        if let Some(Value::Array(parts)) = msg.get("content") {
                            for p in parts {
                                if p.get("type").and_then(Value::as_str) != Some("toolCall") {
                                    continue;
                                }
                                let name = p
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned();
                                if name == "talk_to_user"
                                    && let Some(t) = p
                                        .get("arguments")
                                        .and_then(|a| a.get("text"))
                                        .and_then(Value::as_str)
                                {
                                    said = true;
                                    if !text.is_empty() {
                                        text.push('\n');
                                    }
                                    text.push_str(t);
                                }
                                let summary = p
                                    .get("intent")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned();
                                if !name.is_empty() {
                                    tools.push(TranscriptTool { name, summary });
                                }
                            }
                        }
                        if !text.trim().is_empty() || !tools.is_empty() {
                            messages.push(TranscriptMessage {
                                ts,
                                role: "assistant".to_owned(),
                                author: String::new(),
                                said,
                                text,
                                tools,
                            });
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    Ok(Some(TranscriptPage {
        title,
        messages,
        cursor: start,
        more: start > 0,
    }))
}

// ── Activity Scanner & Aggregator (`activity.db`) ────────────────────────────
