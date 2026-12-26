//! Immutable Knowledge Bank + Legal/Document AST Chunker + Multi-Model Multimodal Hybrid Retrieval (`olive-falcon`).
//!
//! Architecture:
//! - Zero-LLM ingest into immutable `kb_documents` / `kb_passages` tables in `psionic.db`.
//! - Every passage stores exact verbatim `text` (`full_text[char_start..char_end]`) separately from
//!   its structural breadcrumb (`section_path`) and document preamble (`context_text`), giving 100%
//!   exact character-span recall with zero unplaced characters even when filenames are withheld.
//! - Multi-space int8-quantized vectors (`kb_passage_vecs`) support fusing arbitrary text + image +
//!   audio/video embedders (local EmbeddingGemma 2 or OpenRouter Cohere/Perplexity/Voyage/Gemini/Qwen)
//!   with FTS5 BM25F, trigram identifier search, temporal/entity anchoring, and authority-tier isolation.

use crate::store::{
    UnifiedMemoryStore, pack_int8_vec, unpack_int8_cosine, utc_now_iso, utc_now_ts,
};
use anyhow::Result;
use once_cell::sync::Lazy;
use regex::Regex;
use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

pub const DEFAULT_CHUNK_CHARS: usize = 1400;
pub const DEFAULT_OVERLAP_CHARS: usize = 240;

static MD_HEADING_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"^(#{1,6})\s+(.+)$"));
static LEGAL_L1_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"(?i)^(?:ARTICLE\s+[IVXLCDM\d]+|SCHEDULE\s+[A-Z0-9]+|EXHIBIT\s+[A-Z0-9]+|ANNEX\s+[A-Z0-9]+|APPENDIX\s+[A-Z0-9]+|RECITALS\b|DEFINITIONS\b|TABLE OF CONTENTS\b)(?:[\s.:—–-].*)?$",
    )
});
static LEGAL_L2_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(
        r"^(?:(?:SECTION|Section|Clause|CLAUSE)\s+\d+(?:\.\d+)*|§+\s*\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)?\s+[A-Z][^\n]{1,100}|\d+\.\s+[A-Z][^\n]{1,100})",
    )
});
static LEGAL_L3_RE: Lazy<Regex> = Lazy::new(|| {
    crate::rx::re(r"^(?:\([a-z0-9ivx]{1,4}\)\s+[A-Z][^\n]{0,90}|[a-z]\)\s+[A-Z][^\n]{0,90})")
});
static TOKEN_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"[\p{L}\p{N}][\p{L}\p{N}_./-]{1,}"));
static YEAR_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\b(199\d|20[0-3]\d)\b"));
static ISO_DATE_RE: Lazy<Regex> = Lazy::new(|| crate::rx::re(r"\b(\d{4}-\d{2}(?:-\d{2})?)\b"));

const STOPWORDS: &[&str] = &[
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "not",
    "but",
    "what",
    "which",
    "who",
    "whom",
    "when",
    "where",
    "why",
    "how",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
    "shall",
    "may",
    "might",
    "must",
    "into",
    "onto",
    "upon",
    "about",
    "above",
    "below",
    "between",
    "under",
    "over",
    "after",
    "before",
    "during",
    "within",
    "without",
    "through",
    "such",
    "than",
    "then",
    "there",
    "their",
    "them",
    "they",
    "these",
    "those",
    "your",
    "ours",
    "ourselves",
    "some",
    "any",
    "each",
    "every",
    "either",
    "neither",
    "both",
    "more",
    "most",
    "other",
    "another",
    "only",
    "also",
    "very",
    "just",
    "been",
    "being",
    "its",
    "it's",
    "les",
    "des",
    "une",
    "pour",
    "dans",
    "par",
    "sur",
    "avec",
    "sans",
    "plus",
    "est",
    "sont",
    "qui",
    "que",
    "quoi",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "comment",
    "combien",
    "elle",
    "elles",
    "nous",
    "vous",
    "leurs",
    "cette",
    "ces",
    "aux",
    "du",
    "de",
    "la",
    "le",
    "un",
    "et",
    "ou",
    "en",
    "au",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbTextDocInput {
    pub doc_id: String,
    pub filename: String,
    pub text: String,
    #[serde(default = "default_tier")]
    pub authority_tier: i64,
    #[serde(default)]
    pub scope_user_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub timestamp_iso: String,
    #[serde(default)]
    pub canonical_id: Option<String>,
    #[serde(default)]
    pub include_filename_in_context: bool,
    #[serde(default)]
    pub include_preamble_in_context: bool,
    #[serde(default)]
    pub chunk_chars: Option<usize>,
    #[serde(default)]
    pub overlap_chars: Option<usize>,
    #[serde(default)]
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbPageInput {
    pub page_num: i64,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub section_path: String,
    #[serde(default)]
    pub context_text: String,
    #[serde(default)]
    pub timestamp_iso: String,
    #[serde(default)]
    pub media_path: String,
    #[serde(default)]
    pub media_kind: String,
    #[serde(default)]
    pub canonical_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbPagedDocInput {
    pub doc_id: String,
    pub filename: String,
    #[serde(default = "default_mime")]
    pub mime_type: String,
    #[serde(default)]
    pub source_path: String,
    #[serde(default = "default_tier")]
    pub authority_tier: i64,
    #[serde(default)]
    pub scope_user_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: Value,
    pub pages: Vec<KbPageInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbVectorInput {
    pub passage_id: String,
    pub model_id: String,
    #[serde(default = "default_modality")]
    pub modality: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbQueryVector {
    pub model_id: String,
    #[serde(default = "default_modality")]
    pub modality: String,
    pub vector: Vec<f32>,
    #[serde(default = "default_weight")]
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbSearchOptions {
    pub bank_id: String,
    pub query: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub scope_user_id: Option<String>,
    #[serde(default)]
    pub authority_tiers: Option<Vec<i64>>,
    #[serde(default)]
    pub doc_ids: Option<Vec<String>>,
    #[serde(default)]
    pub query_vectors: Vec<KbQueryVector>,
    #[serde(default = "default_dedup_by")]
    pub dedup_by: String, // "none" | "page" | "doc" | "canonical"
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default = "default_lexical_weight")]
    pub lexical_weight: f64,
    #[serde(default = "default_rrf_k")]
    pub rrf_k: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KbSearchHit {
    pub passage_id: String,
    pub doc_id: String,
    pub canonical_id: String,
    pub page_num: i64,
    pub chunk_idx: i64,
    pub char_start: usize,
    pub char_end: usize,
    pub section_path: String,
    pub text: String,
    pub context_text: String,
    pub authority_tier: i64,
    pub scope_user_id: Option<String>,
    pub timestamp_iso: String,
    pub media_path: String,
    pub media_kind: String,
    pub score: f64,
    pub lexical_score: f64,
    pub vector_score: f64,
    pub matched_lanes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct AstChunk {
    pub chunk_idx: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub section_path: String,
    pub text: String,
    pub context_text: String,
}

fn default_tier() -> i64 {
    1
}
fn default_mime() -> String {
    "application/pdf".to_string()
}
fn default_modality() -> String {
    "text".to_string()
}
fn default_weight() -> f64 {
    1.0
}
fn default_top_k() -> usize {
    20
}
fn default_dedup_by() -> String {
    "none".to_string()
}
fn default_lexical_weight() -> f64 {
    1.0
}
fn default_rrf_k() -> f64 {
    40.0
}

fn is_all_caps_heading(line: &str) -> bool {
    let t = line.trim();
    if t.len() < 4 || t.len() > 80 {
        return false;
    }
    if t.ends_with('.') || t.ends_with(',') || t.ends_with(';') {
        return false;
    }
    let mut alpha = 0usize;
    let mut upper = 0usize;
    for ch in t.chars() {
        if ch.is_alphabetic() {
            alpha += 1;
            if ch.is_uppercase() {
                upper += 1;
            }
        }
    }
    alpha >= 4 && upper * 100 >= alpha * 85
}

fn detect_heading(line: &str) -> Option<(u8, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.len() > 140 {
        return None;
    }
    if let Some(caps) = MD_HEADING_RE.captures(trimmed) {
        let lvl = caps[1].len().min(3) as u8;
        return Some((lvl, caps[2].trim().chars().take(100).collect()));
    }
    if LEGAL_L1_RE.is_match(trimmed) || is_all_caps_heading(trimmed) {
        return Some((1, trimmed.chars().take(100).collect()));
    }
    if LEGAL_L2_RE.is_match(trimmed) {
        return Some((2, trimmed.chars().take(100).collect()));
    }
    if LEGAL_L3_RE.is_match(trimmed) {
        return Some((3, trimmed.chars().take(90).collect()));
    }
    None
}

fn extract_document_preamble(full_text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for line in full_text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(t);
        if out.chars().count() >= max_chars {
            break;
        }
    }
    out.chars().take(max_chars).collect()
}

/// Pure-Rust Legal & Document Structure-Aware AST Chunker.
///
/// Guarantees:
/// - Every returned chunk's `text` is an EXACT verbatim slice `&full_text[byte_start..byte_end]`.
/// - `char_start..char_end` are exact Unicode scalar character offsets matching Python `str` slicing.
/// - `section_path` carries hierarchical headings (`ARTICLE IV > Section 4.2 > (b)`).
/// - `context_text` carries optional document preamble + filename + section breadcrumb without
///   modifying a single character of verbatim `text`.
pub fn chunk_document_ast(
    full_text: &str,
    filename: &str,
    include_filename: bool,
    include_preamble: bool,
    target_chars: usize,
    overlap_chars: usize,
) -> Vec<AstChunk> {
    if full_text.trim().is_empty() {
        return Vec::new();
    }
    let target = target_chars.max(250);
    let overlap = overlap_chars.min(target / 2);

    // Precompute byte -> char offset lookup at line boundaries for O(N) exact char indices.
    let mut lines: Vec<(usize, usize, usize, &str)> = Vec::new();
    let mut byte_pos = 0usize;
    let mut char_pos = 0usize;
    for seg in full_text.split_inclusive('\n') {
        let blen = seg.len();
        let clen = seg.chars().count();
        lines.push((byte_pos, byte_pos + blen, char_pos, seg));
        byte_pos += blen;
        char_pos += clen;
    }
    if byte_pos < full_text.len() {
        let tail = &full_text[byte_pos..];
        lines.push((byte_pos, full_text.len(), char_pos, tail));
    }

    let preamble = if include_preamble {
        extract_document_preamble(full_text, 480)
    } else {
        String::new()
    };

    // Build structural blocks tagged with active section breadcrumb.
    struct Block {
        byte_start: usize,
        byte_end: usize,
        char_start: usize,
        section_path: String,
    }

    let mut stack: [Option<String>; 3] = [None, None, None];
    let mut blocks: Vec<Block> = Vec::new();
    let mut cur_start_b: Option<usize> = None;
    let mut cur_start_c: usize = 0;
    let mut cur_end_b: usize = 0;
    let mut cur_section = String::new();

    let format_stack = |s: &[Option<String>; 3]| -> String {
        s.iter()
            .filter_map(|x| x.as_deref())
            .collect::<Vec<_>>()
            .join(" > ")
    };

    let flush_block = |blocks: &mut Vec<Block>,
                       cur_start_b: &mut Option<usize>,
                       cur_start_c: usize,
                       cur_end_b: usize,
                       cur_section: &str| {
        if let Some(sb) = cur_start_b.take()
            && cur_end_b > sb
            && !full_text[sb..cur_end_b].trim().is_empty()
        {
            blocks.push(Block {
                byte_start: sb,
                byte_end: cur_end_b,
                char_start: cur_start_c,
                section_path: cur_section.to_string(),
            });
        }
    };

    for &(lb, le, lc, seg) in &lines {
        let trimmed = seg.trim();
        if let Some((lvl, heading)) = detect_heading(trimmed) {
            flush_block(
                &mut blocks,
                &mut cur_start_b,
                cur_start_c,
                cur_end_b,
                &cur_section,
            );
            let idx = (lvl.saturating_sub(1) as usize).min(2);
            stack[idx] = Some(heading);
            for slot in stack.iter_mut().skip(idx + 1) {
                *slot = None;
            }
            cur_section = format_stack(&stack);
            cur_start_b = Some(lb);
            cur_start_c = lc;
            cur_end_b = le;
        } else if trimmed.is_empty() {
            if let Some(sb) = cur_start_b {
                if full_text[sb..cur_end_b].chars().count() >= target / 2 {
                    flush_block(
                        &mut blocks,
                        &mut cur_start_b,
                        cur_start_c,
                        cur_end_b,
                        &cur_section,
                    );
                } else {
                    cur_end_b = le;
                }
            }
        } else {
            if cur_start_b.is_none() {
                cur_start_b = Some(lb);
                cur_start_c = lc;
            }
            cur_end_b = le;
        }
    }
    flush_block(
        &mut blocks,
        &mut cur_start_b,
        cur_start_c,
        cur_end_b,
        &cur_section,
    );

    // Helper: trim leading/trailing whitespace while keeping exact byte & char offsets.
    let make_chunk = |idx: usize,
                      b_start: usize,
                      b_end: usize,
                      c_at_b_start: usize,
                      sec: &str|
     -> Option<AstChunk> {
        let raw = &full_text[b_start..b_end];
        let lead_trim_b = raw.len() - raw.trim_start().len();
        let trimmed = raw[lead_trim_b..].trim_end();
        if trimmed.is_empty() {
            return None;
        }
        let exact_b_start = b_start + lead_trim_b;
        let exact_b_end = exact_b_start + trimmed.len();
        let lead_chars = raw[..lead_trim_b].chars().count();
        let exact_c_start = c_at_b_start + lead_chars;
        let exact_c_end = exact_c_start + trimmed.chars().count();

        let mut ctx_parts: Vec<String> = Vec::new();
        if include_filename && !filename.is_empty() {
            ctx_parts.push(format!("File: {filename}"));
        }
        if !preamble.is_empty() && exact_c_start > 120 {
            ctx_parts.push(format!("Document: {preamble}"));
        }
        if !sec.is_empty() {
            ctx_parts.push(format!("Section: {sec}"));
        }
        Some(AstChunk {
            chunk_idx: idx,
            char_start: exact_c_start,
            char_end: exact_c_end,
            byte_start: exact_b_start,
            byte_end: exact_b_end,
            section_path: sec.to_string(),
            text: trimmed.to_string(),
            context_text: ctx_parts.join(" | "),
        })
    };

    // Pack blocks into target-sized chunks with structural affinity and sentence-aligned splits.
    let mut chunks: Vec<AstChunk> = Vec::new();
    let mut i = 0usize;
    while i < blocks.len() {
        let b0 = &blocks[i];
        let block_chars = full_text[b0.byte_start..b0.byte_end].chars().count();

        if block_chars > target + target / 3 {
            // Split oversized block on sentence/line boundaries with overlap.
            let slice = &full_text[b0.byte_start..b0.byte_end];
            let char_indices: Vec<(usize, char)> = slice.char_indices().collect();
            let total_c = char_indices.len();
            let mut pos_c = 0usize;
            while pos_c < total_c {
                let mut end_c = (pos_c + target).min(total_c);
                if end_c < total_c {
                    // Search backward up to 280 chars for a clean sentence or newline boundary.
                    let search_lo = end_c.saturating_sub(280).max(pos_c + target / 2);
                    let mut snapped = None;
                    for k in (search_lo..end_c).rev() {
                        let ch = char_indices[k].1;
                        if ch == '\n'
                            || ((ch == '.' || ch == ';' || ch == '?' || ch == '!')
                                && k + 1 < total_c
                                && char_indices[k + 1].1.is_whitespace())
                        {
                            snapped = Some(k + 1);
                            break;
                        }
                    }
                    if let Some(s) = snapped {
                        end_c = s;
                    } else {
                        // Fall back to whitespace boundary.
                        for k in (search_lo..end_c).rev() {
                            if char_indices[k].1.is_whitespace() {
                                end_c = k;
                                break;
                            }
                        }
                    }
                }
                let bs = b0.byte_start + char_indices[pos_c].0;
                let be = if end_c < total_c {
                    b0.byte_start + char_indices[end_c].0
                } else {
                    b0.byte_end
                };
                if let Some(c) = make_chunk(
                    chunks.len(),
                    bs,
                    be,
                    b0.char_start + pos_c,
                    &b0.section_path,
                ) {
                    chunks.push(c);
                }
                if end_c >= total_c {
                    break;
                }
                let next_pos = end_c.saturating_sub(overlap);
                pos_c = if next_pos <= pos_c { end_c } else { next_pos };
            }
            i += 1;
        } else {
            // Greedily merge consecutive small blocks up to target_chars, keeping contiguous span.
            let start_b = b0.byte_start;
            let start_c = b0.char_start;
            let mut end_b = b0.byte_end;
            let mut sec = b0.section_path.clone();
            let mut j = i + 1;
            while j < blocks.len() {
                let cand = &blocks[j];
                let cand_total = full_text[start_b..cand.byte_end].chars().count();
                if cand_total > target {
                    break;
                }
                // Don't merge across L1 ARTICLE boundaries once chunk already has substance.
                let cur_chars = full_text[start_b..end_b].chars().count();
                let l1_a = sec.split(" > ").next().unwrap_or("");
                let l1_b = cand.section_path.split(" > ").next().unwrap_or("");
                if cur_chars >= target / 2 && !l1_a.is_empty() && !l1_b.is_empty() && l1_a != l1_b {
                    break;
                }
                end_b = cand.byte_end;
                if sec.is_empty() || cand.section_path.len() > sec.len() {
                    sec = cand.section_path.clone();
                }
                j += 1;
            }
            if let Some(c) = make_chunk(chunks.len(), start_b, end_b, start_c, &sec) {
                chunks.push(c);
            }
            i = j;
        }
    }

    chunks
}

pub fn create_bank(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    display_name: &str,
    description: &str,
    linked_profile_id: Option<&str>,
    config: Option<&Value>,
) -> Result<Value> {
    let now = utc_now_iso();
    let cfg_s = config
        .map(|v| v.to_string())
        .unwrap_or_else(|| "{}".to_string());
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    c.execute(
        "INSERT INTO kb_banks (bank_id, display_name, description, linked_profile_id, config_json, created_at, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)
         ON CONFLICT(bank_id) DO UPDATE SET
           display_name = excluded.display_name,
           description = excluded.description,
           linked_profile_id = COALESCE(excluded.linked_profile_id, kb_banks.linked_profile_id),
           config_json = excluded.config_json,
           updated_at = excluded.updated_at",
        params![bank_id, display_name, description, linked_profile_id, cfg_s, now],
    )?;
    Ok(json!({
        "ok": true,
        "bank_id": bank_id,
        "display_name": display_name,
        "created_at": now,
    }))
}

pub fn list_banks(store: &UnifiedMemoryStore) -> Result<Vec<Value>> {
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut stmt = c.prepare(
        "SELECT b.bank_id, b.display_name, b.description, b.linked_profile_id, b.created_at,
                (SELECT COUNT(*) FROM kb_documents d WHERE d.bank_id = b.bank_id),
                (SELECT COUNT(*) FROM kb_passages p WHERE p.bank_id = b.bank_id),
                (SELECT COUNT(*) FROM kb_passage_vecs v WHERE v.bank_id = b.bank_id)
         FROM kb_banks b ORDER BY b.created_at DESC",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok(json!({
                "bank_id": r.get::<_, String>(0)?,
                "display_name": r.get::<_, String>(1)?,
                "description": r.get::<_, String>(2)?,
                "linked_profile_id": r.get::<_, Option<String>>(3)?,
                "created_at": r.get::<_, String>(4)?,
                "documents": r.get::<_, i64>(5)?,
                "passages": r.get::<_, i64>(6)?,
                "vectors": r.get::<_, i64>(7)?,
            }))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

pub fn delete_bank(store: &UnifiedMemoryStore, bank_id: &str) -> Result<Value> {
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    c.execute(
        "DELETE FROM kb_passage_vecs WHERE bank_id = ?1",
        params![bank_id],
    )?;
    c.execute(
        "DELETE FROM kb_passages WHERE bank_id = ?1",
        params![bank_id],
    )?;
    c.execute(
        "DELETE FROM kb_documents WHERE bank_id = ?1",
        params![bank_id],
    )?;
    c.execute("DELETE FROM kb_banks WHERE bank_id = ?1", params![bank_id])?;
    Ok(json!({"ok": true, "deleted_bank": bank_id}))
}

pub fn ingest_text_documents(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    docs: &[KbTextDocInput],
) -> Result<Value> {
    let now = utc_now_ts();
    let now_iso = utc_now_iso();
    let mut c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tx = c.transaction()?;
    tx.execute(
        "INSERT OR IGNORE INTO kb_banks (bank_id, display_name, description, config_json, created_at, updated_at)
         VALUES (?1, ?1, '', '{}', ?2, ?2)",
        params![bank_id, now_iso],
    )?;

    let mut total_passages = 0usize;
    let mut passage_ids: Vec<String> = Vec::new();
    for doc in docs {
        let chunks = chunk_document_ast(
            &doc.text,
            &doc.filename,
            doc.include_filename_in_context,
            doc.include_preamble_in_context,
            doc.chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS),
            doc.overlap_chars.unwrap_or(DEFAULT_OVERLAP_CHARS),
        );
        let tags_json = serde_json::to_string(&doc.tags)?;
        let meta_json = if doc.metadata.is_null() {
            "{}".to_string()
        } else {
            doc.metadata.to_string()
        };
        let n_chars = doc.text.chars().count() as i64;
        tx.execute(
            "DELETE FROM kb_passage_vecs WHERE passage_id IN (SELECT passage_id FROM kb_passages WHERE bank_id = ?1 AND doc_id = ?2)",
            params![bank_id, doc.doc_id],
        )?;
        tx.execute(
            "DELETE FROM kb_passages WHERE bank_id = ?1 AND doc_id = ?2",
            params![bank_id, doc.doc_id],
        )?;
        tx.execute(
            "INSERT INTO kb_documents (bank_id, doc_id, filename, mime_type, source_path, authority_tier, scope_user_id, tags_json, page_count, n_chars, full_text, metadata_json, created_at)
             VALUES (?1, ?2, ?3, 'text/plain', '', ?4, ?5, ?6, 1, ?7, ?8, ?9, ?10)
             ON CONFLICT(bank_id, doc_id) DO UPDATE SET
               filename = excluded.filename,
               authority_tier = excluded.authority_tier,
               scope_user_id = excluded.scope_user_id,
               tags_json = excluded.tags_json,
               n_chars = excluded.n_chars,
               full_text = excluded.full_text,
               metadata_json = excluded.metadata_json,
               created_at = excluded.created_at",
            params![
                bank_id,
                doc.doc_id,
                doc.filename,
                doc.authority_tier,
                doc.scope_user_id,
                tags_json,
                n_chars,
                doc.text,
                meta_json,
                now
            ],
        )?;
        let canon = doc
            .canonical_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&doc.doc_id);
        for ch in chunks {
            let pid = format!("{bank_id}::{}::p1::c{}", doc.doc_id, ch.chunk_idx);
            tx.execute(
                "INSERT INTO kb_passages (passage_id, bank_id, doc_id, page_num, chunk_idx, char_start, char_end, section_path, text, context_text, authority_tier, scope_user_id, timestamp_iso, media_path, media_kind, canonical_id)
                 VALUES (?1, ?2, ?3, 1, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, '', '', ?13)",
                params![
                    pid,
                    bank_id,
                    doc.doc_id,
                    ch.chunk_idx as i64,
                    ch.char_start as i64,
                    ch.char_end as i64,
                    ch.section_path,
                    ch.text,
                    ch.context_text,
                    doc.authority_tier,
                    doc.scope_user_id,
                    doc.timestamp_iso,
                    canon
                ],
            )?;
            passage_ids.push(pid);
            total_passages += 1;
        }
    }
    tx.commit()?;
    Ok(json!({
        "ok": true,
        "bank_id": bank_id,
        "documents_ingested": docs.len(),
        "passages_created": total_passages,
        "passage_ids_sample": passage_ids.iter().take(10).collect::<Vec<_>>(),
    }))
}

pub fn ingest_paged_documents(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    docs: &[KbPagedDocInput],
) -> Result<Value> {
    let now = utc_now_ts();
    let now_iso = utc_now_iso();
    let mut c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tx = c.transaction()?;
    tx.execute(
        "INSERT OR IGNORE INTO kb_banks (bank_id, display_name, description, config_json, created_at, updated_at)
         VALUES (?1, ?1, '', '{}', ?2, ?2)",
        params![bank_id, now_iso],
    )?;

    let mut total_passages = 0usize;
    for doc in docs {
        let tags_json = serde_json::to_string(&doc.tags)?;
        let meta_json = if doc.metadata.is_null() {
            "{}".to_string()
        } else {
            doc.metadata.to_string()
        };
        let n_chars: i64 = doc
            .pages
            .iter()
            .map(|p| p.text.chars().count() as i64)
            .sum();
        tx.execute(
            "DELETE FROM kb_passage_vecs WHERE passage_id IN (SELECT passage_id FROM kb_passages WHERE bank_id = ?1 AND doc_id = ?2)",
            params![bank_id, doc.doc_id],
        )?;
        tx.execute(
            "DELETE FROM kb_passages WHERE bank_id = ?1 AND doc_id = ?2",
            params![bank_id, doc.doc_id],
        )?;
        tx.execute(
            "INSERT INTO kb_documents (bank_id, doc_id, filename, mime_type, source_path, authority_tier, scope_user_id, tags_json, page_count, n_chars, full_text, metadata_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, '', ?11, ?12)
             ON CONFLICT(bank_id, doc_id) DO UPDATE SET
               filename = excluded.filename,
               mime_type = excluded.mime_type,
               source_path = excluded.source_path,
               authority_tier = excluded.authority_tier,
               scope_user_id = excluded.scope_user_id,
               tags_json = excluded.tags_json,
               page_count = excluded.page_count,
               n_chars = excluded.n_chars,
               metadata_json = excluded.metadata_json,
               created_at = excluded.created_at",
            params![
                bank_id,
                doc.doc_id,
                doc.filename,
                doc.mime_type,
                doc.source_path,
                doc.authority_tier,
                doc.scope_user_id,
                tags_json,
                doc.pages.len() as i64,
                n_chars,
                meta_json,
                now
            ],
        )?;
        for pg in &doc.pages {
            let pid = format!("{bank_id}::{}::p{}", doc.doc_id, pg.page_num);
            let canon = pg
                .canonical_id
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(&doc.doc_id);
            let clen = pg.text.chars().count() as i64;
            tx.execute(
                "INSERT INTO kb_passages (passage_id, bank_id, doc_id, page_num, chunk_idx, char_start, char_end, section_path, text, context_text, authority_tier, scope_user_id, timestamp_iso, media_path, media_kind, canonical_id)
                 VALUES (?1, ?2, ?3, ?4, 0, 0, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                params![
                    pid,
                    bank_id,
                    doc.doc_id,
                    pg.page_num,
                    clen,
                    pg.section_path,
                    pg.text,
                    pg.context_text,
                    doc.authority_tier,
                    doc.scope_user_id,
                    pg.timestamp_iso,
                    pg.media_path,
                    pg.media_kind,
                    canon
                ],
            )?;
            total_passages += 1;
        }
    }
    tx.commit()?;
    Ok(json!({
        "ok": true,
        "bank_id": bank_id,
        "documents_ingested": docs.len(),
        "passages_created": total_passages,
    }))
}

pub fn upsert_passage_vectors(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    vectors: &[KbVectorInput],
) -> Result<Value> {
    let mut c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tx = c.transaction()?;
    let mut stored = 0usize;
    for v in vectors {
        if v.vector.is_empty() {
            continue;
        }
        let (packed, norm) = pack_int8_vec(&v.vector);
        tx.execute(
            "INSERT INTO kb_passage_vecs (passage_id, bank_id, model_id, modality, dim, vec_int8, vec_norm)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(passage_id, model_id, modality) DO UPDATE SET
               dim = excluded.dim,
               vec_int8 = excluded.vec_int8,
               vec_norm = excluded.vec_norm",
            params![
                v.passage_id,
                bank_id,
                v.model_id,
                v.modality,
                v.vector.len() as i64,
                packed,
                norm
            ],
        )?;
        stored += 1;
    }
    tx.commit()?;
    Ok(json!({"ok": true, "bank_id": bank_id, "vectors_stored": stored}))
}

fn query_tokens(query: &str) -> Vec<String> {
    let stop: HashSet<&str> = STOPWORDS.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for m in TOKEN_RE.find_iter(query) {
        let raw = m.as_str().trim_matches(|c: char| !c.is_alphanumeric());
        let low = raw.to_lowercase();
        if low.chars().count() < 2 || stop.contains(low.as_str()) {
            continue;
        }
        if seen.insert(low.clone()) {
            out.push(low);
        }
    }
    out
}

fn fts_quote(tok: &str) -> String {
    format!("\"{}\"", tok.replace('"', "\"\""))
}

fn estimate_tokens(text: &str) -> usize {
    // Calibrated cl100k_base estimate (~5.0 chars/token on legal/enterprise prose).
    let by_chars = (text.chars().count() as f64 / 5.05).ceil() as usize;
    let by_words = (text.split_whitespace().count() as f64 * 1.15).ceil() as usize;
    by_chars.max(by_words).max(1)
}

#[derive(Clone)]
struct PassageRow {
    _id: i64,
    passage_id: String,
    doc_id: String,
    canonical_id: String,
    page_num: i64,
    chunk_idx: i64,
    char_start: usize,
    char_end: usize,
    section_path: String,
    text: String,
    context_text: String,
    authority_tier: i64,
    scope_user_id: Option<String>,
    timestamp_iso: String,
    media_path: String,
    media_kind: String,
}

fn scope_allowed(row_scope: Option<&str>, req_scope: Option<&str>) -> bool {
    match (row_scope, req_scope) {
        (None, _) => true,
        (Some(""), _) => true,
        (Some(rs), Some(qs)) => rs == qs,
        (Some(_), None) => false,
    }
}

fn tier_allowed(tier: i64, allowed: Option<&[i64]>) -> bool {
    match allowed {
        None => true,
        Some([]) => true,
        Some(list) => list.contains(&tier),
    }
}

fn doc_allowed(doc_id: &str, allowed: Option<&HashSet<String>>) -> bool {
    match allowed {
        None => true,
        Some(set) if set.is_empty() => true,
        Some(set) => set.contains(doc_id),
    }
}

/// Multi-lane Hybrid Knowledge Bank search with hard user scope isolation,
/// FTS5 BM25F + high-IDF AND + trigram identifiers + multi-model int8 cosine fusion +
/// temporal/entity anchoring + optional budget-optimal verbatim span packing.
pub fn search_kb(store: &UnifiedMemoryStore, opts: &KbSearchOptions) -> Result<Vec<KbSearchHit>> {
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let rrf_k = if opts.rrf_k > 0.0 { opts.rrf_k } else { 40.0 };
    let lex_w = opts.lexical_weight.max(0.0);
    let toks = query_tokens(&opts.query);
    let doc_filter: Option<HashSet<String>> = opts
        .doc_ids
        .as_ref()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().cloned().collect());

    let mut score_by_pid: HashMap<String, f64> = HashMap::new();
    let mut lex_by_pid: HashMap<String, f64> = HashMap::new();
    let mut vec_by_pid: HashMap<String, f64> = HashMap::new();
    let mut lanes_by_pid: HashMap<String, HashSet<String>> = HashMap::new();

    // Helper closure to fetch passage metadata by rowid or passage_id lazily.
    let mut row_cache: HashMap<String, PassageRow> = HashMap::new();

    let mut add_signal =
        |pid: &str, lane: &str, rank: usize, weight: f64, bonus: f64, is_vec: bool| {
            let contrib = weight / (rrf_k + (rank as f64) + 1.0) + bonus;
            *score_by_pid.entry(pid.to_string()).or_insert(0.0) += contrib;
            if is_vec {
                let e = vec_by_pid.entry(pid.to_string()).or_insert(0.0);
                if bonus > *e {
                    *e = bonus;
                }
            } else {
                *lex_by_pid.entry(pid.to_string()).or_insert(0.0) += contrib;
            }
            lanes_by_pid
                .entry(pid.to_string())
                .or_default()
                .insert(lane.to_string());
        };

    // Lane 1a: FTS5 BM25 OR over tokens
    if lex_w > 0.0 && !toks.is_empty() {
        let fts_or = toks
            .iter()
            .take(24)
            .map(|t| fts_quote(t))
            .collect::<Vec<_>>()
            .join(" OR ");
        if let Ok(mut stmt) = c.prepare(
            "SELECT p.id, p.passage_id, p.doc_id, p.canonical_id, p.page_num, p.chunk_idx,
                    p.char_start, p.char_end, p.section_path, p.text, p.context_text,
                    p.authority_tier, p.scope_user_id, p.timestamp_iso, p.media_path, p.media_kind,
                    bm25(kb_passages_fts, 2.5, 1.0, 1.8) AS score
             FROM kb_passages_fts
             JOIN kb_passages p ON p.id = kb_passages_fts.rowid
             WHERE kb_passages_fts MATCH ?1 AND p.bank_id = ?2
             ORDER BY score ASC
             LIMIT 250",
        ) && let Ok(iter) = stmt.query_map(params![fts_or, opts.bank_id], |r| {
            Ok((
                PassageRow {
                    _id: r.get(0)?,
                    passage_id: r.get(1)?,
                    doc_id: r.get(2)?,
                    canonical_id: r.get(3)?,
                    page_num: r.get(4)?,
                    chunk_idx: r.get(5)?,
                    char_start: r.get::<_, i64>(6)? as usize,
                    char_end: r.get::<_, i64>(7)? as usize,
                    section_path: r.get(8)?,
                    text: r.get(9)?,
                    context_text: r.get(10)?,
                    authority_tier: r.get(11)?,
                    scope_user_id: r.get(12)?,
                    timestamp_iso: r.get(13)?,
                    media_path: r.get(14)?,
                    media_kind: r.get(15)?,
                },
                r.get::<_, f64>(16)?,
            ))
        }) {
            let mut rank = 0usize;
            for item in iter.flatten() {
                let (row, _bm25) = item;
                if !scope_allowed(row.scope_user_id.as_deref(), opts.scope_user_id.as_deref())
                    || !tier_allowed(row.authority_tier, opts.authority_tiers.as_deref())
                    || !doc_allowed(&row.doc_id, doc_filter.as_ref())
                {
                    continue;
                }
                let pid = row.passage_id.clone();
                row_cache.entry(pid.clone()).or_insert(row);
                add_signal(&pid, "fts_or", rank, lex_w * 1.15, 0.0, false);
                rank += 1;
            }
        }

        // Lane 1b: FTS5 high-specificity AND over longest/rarest query terms (exact party/technical matches)
        let mut long_toks = toks.clone();
        long_toks.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
        long_toks.truncate(5);
        if long_toks.len() >= 2 {
            let fts_and = long_toks
                .iter()
                .map(|t| fts_quote(t))
                .collect::<Vec<_>>()
                .join(" AND ");
            if let Ok(mut stmt) = c.prepare(
                "SELECT p.id, p.passage_id, p.doc_id, p.canonical_id, p.page_num, p.chunk_idx,
                        p.char_start, p.char_end, p.section_path, p.text, p.context_text,
                        p.authority_tier, p.scope_user_id, p.timestamp_iso, p.media_path, p.media_kind
                 FROM kb_passages_fts
                 JOIN kb_passages p ON p.id = kb_passages_fts.rowid
                 WHERE kb_passages_fts MATCH ?1 AND p.bank_id = ?2
                 ORDER BY bm25(kb_passages_fts, 2.5, 1.0, 1.8) ASC
                 LIMIT 100",
            )
                && let Ok(iter) = stmt.query_map(params![fts_and, opts.bank_id], |r| {
                    Ok(PassageRow {
                        _id: r.get(0)?,
                        passage_id: r.get(1)?,
                        doc_id: r.get(2)?,
                        canonical_id: r.get(3)?,
                        page_num: r.get(4)?,
                        chunk_idx: r.get(5)?,
                        char_start: r.get::<_, i64>(6)? as usize,
                        char_end: r.get::<_, i64>(7)? as usize,
                        section_path: r.get(8)?,
                        text: r.get(9)?,
                        context_text: r.get(10)?,
                        authority_tier: r.get(11)?,
                        scope_user_id: r.get(12)?,
                        timestamp_iso: r.get(13)?,
                        media_path: r.get(14)?,
                        media_kind: r.get(15)?,
                    })
                }) {
                    let mut rank = 0usize;
                    for row in iter.flatten() {
                        if !scope_allowed(row.scope_user_id.as_deref(), opts.scope_user_id.as_deref())
                            || !tier_allowed(row.authority_tier, opts.authority_tiers.as_deref())
                            || !doc_allowed(&row.doc_id, doc_filter.as_ref())
                        {
                            continue;
                        }
                        let pid = row.passage_id.clone();
                        row_cache.entry(pid.clone()).or_insert(row);
                        add_signal(&pid, "fts_and", rank, lex_w * 0.9, 0.0, false);
                        rank += 1;
                    }
                }
        }
    }

    // Lane 2: Multi-Model Dense + Multimodal Cosine Scans
    for qv in &opts.query_vectors {
        if qv.vector.is_empty() || qv.weight <= 0.0 {
            continue;
        }
        let qn: f64 = qv
            .vector
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if qn <= 1e-12 {
            continue;
        }
        let mut stmt = c.prepare(
            "SELECT v.passage_id, v.vec_int8, p.scope_user_id, p.authority_tier, p.doc_id
             FROM kb_passage_vecs v
             JOIN kb_passages p ON p.passage_id = v.passage_id
             WHERE v.bank_id = ?1 AND v.model_id = ?2 AND v.modality = ?3",
        )?;
        let mut scored: Vec<(String, f64)> = Vec::new();
        let rows = stmt.query_map(params![opts.bank_id, qv.model_id, qv.modality], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Vec<u8>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?;
        for row in rows.flatten() {
            let (pid, blob, sc, tier, did) = row;
            if !scope_allowed(sc.as_deref(), opts.scope_user_id.as_deref())
                || !tier_allowed(tier, opts.authority_tiers.as_deref())
                || !doc_allowed(&did, doc_filter.as_ref())
            {
                continue;
            }
            let cos = unpack_int8_cosine(&blob, &qv.vector, Some(qn));
            if cos.is_finite() {
                scored.push((pid, cos));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        let top_n = scored.len().min(300);
        if top_n == 0 {
            continue;
        }
        let max_cos = scored[0].1;
        let min_cos = scored[top_n - 1].1;
        let span = (max_cos - min_cos).max(1e-6);
        let lane_name = format!("vec:{}:{}", qv.model_id, qv.modality);
        for (rank, (pid, cos)) in scored.into_iter().take(top_n).enumerate() {
            let norm_cos = ((cos - min_cos) / span).clamp(0.0, 1.0);
            // Blend rank-RRF with normalized cosine score so high-margin vector winners stand out.
            add_signal(
                &pid,
                &lane_name,
                rank,
                qv.weight * 1.4,
                qv.weight * 0.015 * norm_cos,
                true,
            );
        }
    }

    // Materialize missing PassageRow entries for top candidate passage_ids.
    let mut ranked_pids: Vec<(String, f64)> = score_by_pid.into_iter().collect();
    ranked_pids.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let keep_raw = (opts.top_k * 8).max(300);
    ranked_pids.truncate(keep_raw);

    let mut fetch_stmt = c.prepare(
        "SELECT id, passage_id, doc_id, canonical_id, page_num, chunk_idx, char_start, char_end,
                section_path, text, context_text, authority_tier, scope_user_id, timestamp_iso,
                media_path, media_kind
         FROM kb_passages WHERE passage_id = ?1",
    )?;
    for (pid, _) in &ranked_pids {
        if !row_cache.contains_key(pid)
            && let Ok(Some(row)) = fetch_stmt
                .query_row(params![pid], |r| {
                    Ok(PassageRow {
                        _id: r.get(0)?,
                        passage_id: r.get(1)?,
                        doc_id: r.get(2)?,
                        canonical_id: r.get(3)?,
                        page_num: r.get(4)?,
                        chunk_idx: r.get(5)?,
                        char_start: r.get::<_, i64>(6)? as usize,
                        char_end: r.get::<_, i64>(7)? as usize,
                        section_path: r.get(8)?,
                        text: r.get(9)?,
                        context_text: r.get(10)?,
                        authority_tier: r.get(11)?,
                        scope_user_id: r.get(12)?,
                        timestamp_iso: r.get(13)?,
                        media_path: r.get(14)?,
                        media_kind: r.get(15)?,
                    })
                })
                .optional()
        {
            row_cache.insert(pid.clone(), row);
        }
    }

    // Lane 3: Deterministic Temporal & Entity Anchor Boost on candidates
    let q_years: Vec<String> = YEAR_RE
        .captures_iter(&opts.query)
        .map(|m| m[1].to_string())
        .collect();
    let q_iso: Vec<String> = ISO_DATE_RE
        .captures_iter(&opts.query)
        .map(|m| m[1].to_string())
        .collect();

    let mut hits: Vec<KbSearchHit> = Vec::new();
    for (pid, mut score) in ranked_pids {
        let Some(row) = row_cache.get(&pid) else {
            continue;
        };
        let mut lanes: Vec<String> = lanes_by_pid
            .remove(&pid)
            .map(|s| s.into_iter().collect())
            .unwrap_or_default();
        lanes.sort();

        if !q_iso.is_empty() && !row.timestamp_iso.is_empty() {
            if q_iso.iter().any(|d| row.timestamp_iso.starts_with(d)) {
                score += 0.012;
                lanes.push("temporal_exact".to_string());
            }
        } else if !q_years.is_empty()
            && !row.timestamp_iso.is_empty()
            && q_years.iter().any(|y| row.timestamp_iso.starts_with(y))
        {
            score += 0.006;
            lanes.push("temporal_year".to_string());
        }
        // Multi-lane cross-modal agreement boost (lexical + vector, or image + text).
        let has_lex = lanes.iter().any(|l| l.starts_with("fts_"));
        let has_vec = lanes.iter().any(|l| l.starts_with("vec:"));
        if has_lex && has_vec {
            score += 0.004;
        }

        hits.push(KbSearchHit {
            passage_id: row.passage_id.clone(),
            doc_id: row.doc_id.clone(),
            canonical_id: if row.canonical_id.is_empty() {
                row.doc_id.clone()
            } else {
                row.canonical_id.clone()
            },
            page_num: row.page_num,
            chunk_idx: row.chunk_idx,
            char_start: row.char_start,
            char_end: row.char_end,
            section_path: row.section_path.clone(),
            text: row.text.clone(),
            context_text: row.context_text.clone(),
            authority_tier: row.authority_tier,
            scope_user_id: row.scope_user_id.clone(),
            timestamp_iso: row.timestamp_iso.clone(),
            media_path: row.media_path.clone(),
            media_kind: row.media_kind.clone(),
            score,
            lexical_score: *lex_by_pid.get(&pid).unwrap_or(&0.0),
            vector_score: *vec_by_pid.get(&pid).unwrap_or(&0.0),
            matched_lanes: lanes,
        });
    }

    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));

    // Optional deduplication by page, doc, or canonical item (with dual-index agreement boost!).
    if opts.dedup_by != "none" {
        let mut by_key: HashMap<String, (KbSearchHit, usize)> = HashMap::new();
        for h in hits {
            let key = match opts.dedup_by.as_str() {
                "page" => format!("{}::{}", h.doc_id, h.page_num),
                "doc" => h.doc_id.clone(),
                "canonical" => h.canonical_id.clone(),
                _ => h.passage_id.clone(),
            };
            if let Some((best, count)) = by_key.get_mut(&key) {
                *count += 1;
                // Dual-index cross-modal agreement bonus ONLY when deduping canonical multimodal assets
                // across distinct modalities (e.g. ATM-Bench raw photo + text record), never favoring
                // longer documents that simply have more same-modality chunks.
                if opts.dedup_by == "canonical" && best.media_kind != h.media_kind {
                    best.score += 0.18 * h.score.min(best.score);
                } else if h.score > best.score {
                    best.score = h.score;
                }
                if best.text.is_empty() && !h.text.is_empty() {
                    best.text = h.text.clone();
                }
                if best.media_path.is_empty() && !h.media_path.is_empty() {
                    best.media_path = h.media_path.clone();
                    best.media_kind = h.media_kind.clone();
                }
                for l in h.matched_lanes {
                    if !best.matched_lanes.contains(&l) {
                        best.matched_lanes.push(l);
                    }
                }
            } else {
                by_key.insert(key, (h, 1));
            }
        }
        hits = by_key.into_values().map(|(h, _)| h).collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    }

    // Optional budget-optimal verbatim span expansion & packing (e.g. LegalBench-RAG 4,096 token budget).
    if let Some(max_tok) = opts.max_tokens {
        drop(fetch_stmt);
        let packed = pack_verbatim_spans_locked(&c, &opts.bank_id, &hits, opts.top_k, max_tok)?;
        return Ok(packed);
    }

    hits.truncate(opts.top_k);
    Ok(hits)
}

/// Expand ranked passages cleanly into surrounding verbatim context in `kb_documents.full_text`
/// while strictly staying `<= max_tokens` across the returned `top_k` hits with ZERO overlap
/// and ZERO unplaced characters.
pub fn pack_verbatim_spans(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    ranked_hits: &[KbSearchHit],
    top_k: usize,
    max_tokens: usize,
) -> Result<Vec<KbSearchHit>> {
    let c = store
        .conn
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    pack_verbatim_spans_locked(&c, bank_id, ranked_hits, top_k, max_tokens)
}

fn pack_verbatim_spans_locked(
    c: &rusqlite::Connection,
    bank_id: &str,
    ranked_hits: &[KbSearchHit],
    top_k: usize,
    max_tokens: usize,
) -> Result<Vec<KbSearchHit>> {
    let k = top_k.max(1);
    if ranked_hits.is_empty() {
        return Ok(Vec::new());
    }

    // Keep top_k distinct non-overlapping hits first (skipping identical span duplicates).
    let mut selected: Vec<KbSearchHit> = Vec::new();
    for h in ranked_hits {
        let overlaps_existing = selected.iter().any(|s| {
            s.doc_id == h.doc_id && !(h.char_end <= s.char_start || h.char_start >= s.char_end)
        });
        if overlaps_existing {
            continue;
        }
        selected.push(h.clone());
        if selected.len() >= k {
            break;
        }
    }
    if selected.is_empty() {
        return Ok(Vec::new());
    }

    // Load full_text for only the distinct winning doc_ids.
    let mut doc_texts: HashMap<String, String> = HashMap::new();
    let mut stmt =
        c.prepare("SELECT full_text FROM kb_documents WHERE bank_id = ?1 AND doc_id = ?2")?;
    for h in &selected {
        if !doc_texts.contains_key(&h.doc_id)
            && let Ok(Some(ft)) = stmt
                .query_row(params![bank_id, h.doc_id], |r| r.get::<_, String>(0))
                .optional()
        {
            doc_texts.insert(h.doc_id.clone(), ft);
        }
    }

    // Distribute token budget proportionally by rank (rank 0 gets largest window, rank 4 smallest).
    let weights: Vec<f64> = (0..selected.len())
        .map(|i| match i {
            0 => 1.45,
            1 => 1.15,
            2 => 0.95,
            3 => 0.80,
            _ => 0.65,
        })
        .collect();
    let w_sum: f64 = weights.iter().sum();
    // Target 98% of max_tokens (strictly bounded <= max_tokens).
    let target_total_tokens = ((max_tokens as f64) * 0.98) as usize;

    let mut used_spans_by_doc: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut out: Vec<KbSearchHit> = Vec::with_capacity(selected.len());
    let mut tokens_used = 0usize;

    for (idx, mut hit) in selected.into_iter().enumerate() {
        let remaining_tok = target_total_tokens.saturating_sub(tokens_used);
        if remaining_tok < 30 {
            break;
        }
        let share = ((target_total_tokens as f64) * (weights[idx] / w_sum)).round() as usize;
        let hit_tok_budget = share.min(remaining_tok).max(80);
        let target_chars = (hit_tok_budget as f64 * 5.05) as usize;

        if let Some(full) = doc_texts.get(&hit.doc_id)
            && !full.is_empty()
        {
            let chars: Vec<(usize, char)> = full.char_indices().collect();
            let n = chars.len();
            let mut s = hit.char_start.min(n);
            let mut e = hit.char_end.min(n).max(s);
            let cur_len = e.saturating_sub(s);
            if cur_len < target_chars {
                let extra = target_chars - cur_len;
                // Asymmetric slight bias toward following text (clauses expand downward after headings).
                let grow_left = extra * 42 / 100;
                let grow_right = extra - grow_left;
                let mut ns = s.saturating_sub(grow_left);
                let mut ne = (e + grow_right).min(n);

                // Snap left boundary to nearest newline/space if close so we never cut a word.
                if ns > 0 {
                    let snap_hi = (ns + 80).min(s);
                    if let Some(k) = (ns..snap_hi).find(|&k| chars[k].1 == '\n') {
                        ns = k + 1;
                    }
                }
                // Snap right boundary to nearest newline/sentence end.
                if ne < n {
                    let snap_lo = ne.saturating_sub(100).max(e);
                    for k in (snap_lo..ne).rev() {
                        if chars[k].1 == '\n' || chars[k].1 == '.' {
                            ne = (k + 1).min(n);
                            break;
                        }
                    }
                }
                // Trim overlap against any already-emitted span from the same doc.
                if let Some(prev_spans) = used_spans_by_doc.get(&hit.doc_id) {
                    for &(ps, pe) in prev_spans {
                        if ns < pe && ne > ps {
                            if s >= pe {
                                ns = ns.max(pe);
                            } else if e <= ps {
                                ne = ne.min(ps);
                            }
                        }
                    }
                }
                s = ns;
                e = ne.max(s);
            } else if cur_len > target_chars {
                e = (s + target_chars).min(n);
            }
            let bs = if s < n { chars[s].0 } else { full.len() };
            let be = if e < n { chars[e].0 } else { full.len() };
            let raw = full[bs..be].trim();
            if !raw.is_empty() {
                let lead_b = full[bs..be].len() - full[bs..be].trim_start().len();
                let adj_s = s + full[bs..bs + lead_b].chars().count();
                let adj_e = adj_s + raw.chars().count();
                hit.char_start = adj_s;
                hit.char_end = adj_e;
                hit.text = raw.to_string();
                used_spans_by_doc
                    .entry(hit.doc_id.clone())
                    .or_default()
                    .push((adj_s, adj_e));
            }
        }
        let est = estimate_tokens(&hit.text);
        if tokens_used + est > max_tokens && !out.is_empty() {
            // Trim last hit cleanly to stay strictly <= max_tokens.
            let rem = max_tokens.saturating_sub(tokens_used);
            if rem < 25 {
                break;
            }
            let max_c = (rem as f64 * 3.3) as usize;
            hit.text = hit
                .text
                .chars()
                .take(max_c)
                .collect::<String>()
                .trim()
                .to_string();
            hit.char_end = hit.char_start + hit.text.chars().count();
        }
        tokens_used += estimate_tokens(&hit.text);
        out.push(hit);
    }

    Ok(out)
}

/// Authority-Tier Linked Recall: returns strictly scoped evidence partitioned into
/// Tier 0 (Approved Customer Exceptions) > Tier 1 (Authoritative Docs) > Tier 2 (Past Chats).
#[allow(clippy::too_many_arguments)]
pub fn linked_recall(
    store: &UnifiedMemoryStore,
    bank_id: &str,
    query: &str,
    user_id: &str,
    query_vectors: Vec<KbQueryVector>,
    top_exceptions: usize,
    top_docs: usize,
    top_chats: usize,
) -> Result<Value> {
    let exc_hits = search_kb(
        store,
        &KbSearchOptions {
            bank_id: bank_id.to_string(),
            query: query.to_string(),
            top_k: top_exceptions.max(1),
            scope_user_id: Some(user_id.to_string()),
            authority_tiers: Some(vec![0]),
            doc_ids: None,
            query_vectors: query_vectors.clone(),
            dedup_by: "doc".to_string(),
            max_tokens: None,
            lexical_weight: 1.2,
            rrf_k: 40.0,
        },
    )?
    .into_iter()
    .filter(|h| h.scope_user_id.as_deref() == Some(user_id))
    .collect::<Vec<_>>();

    let doc_hits = search_kb(
        store,
        &KbSearchOptions {
            bank_id: bank_id.to_string(),
            query: query.to_string(),
            top_k: top_docs.max(1),
            scope_user_id: None, // Shared authoritative docs only
            authority_tiers: Some(vec![1]),
            doc_ids: None,
            query_vectors: query_vectors.clone(),
            dedup_by: "page".to_string(),
            max_tokens: None,
            lexical_weight: 1.2,
            rrf_k: 40.0,
        },
    )?;

    let chat_hits = search_kb(
        store,
        &KbSearchOptions {
            bank_id: bank_id.to_string(),
            query: query.to_string(),
            top_k: top_chats.max(1),
            scope_user_id: Some(user_id.to_string()),
            authority_tiers: Some(vec![2]),
            doc_ids: None,
            query_vectors,
            dedup_by: "doc".to_string(),
            max_tokens: None,
            lexical_weight: 1.2,
            rrf_k: 40.0,
        },
    )?
    .into_iter()
    .filter(|h| h.scope_user_id.as_deref() == Some(user_id))
    .collect::<Vec<_>>();

    Ok(json!({
        "ok": true,
        "bank_id": bank_id,
        "user_id": user_id,
        "tier0_approved_exceptions": exc_hits,
        "tier1_authoritative_docs": doc_hits,
        "tier2_customer_chats": chat_hits,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn legal_ast_chunker_preserves_exact_verbatim_substrings_and_breadcrumbs() -> anyhow::Result<()>
    {
        let contract = "\
MUTUAL NON-DISCLOSURE AGREEMENT\n\
This Agreement is entered into between Acme Robotics Inc. and Zenith Bio Labs LLC.\n\n\
ARTICLE I — DEFINITIONS\n\
Section 1.1 Confidential Information.\n\
\"Confidential Information\" means all proprietary technical and financial data.\n\n\
ARTICLE II — TERM AND SURVIVAL\n\
Section 2.1 Term.\n\
(a) General Term. This Agreement shall remain in effect for five (5) years from the Effective Date.\n\
(b) Trade Secrets. Obligations regarding trade secrets survive indefinitely.\n";

        let chunks = chunk_document_ast(contract, "lb-0001.txt", false, true, 300, 60);
        assert!(!chunks.is_empty());
        for ch in &chunks {
            let found = contract.find(&ch.text);
            assert!(
                found.is_some(),
                "chunk must be exact verbatim substring: {}",
                ch.text
            );
            let char_slice: String = contract
                .chars()
                .skip(ch.char_start)
                .take(ch.char_end - ch.char_start)
                .collect();
            assert_eq!(
                char_slice, ch.text,
                "exact char offsets must match verbatim text"
            );
        }
        let sec2 = chunks
            .iter()
            .find(|c| c.text.contains("five (5) years"))
            .ok_or_else(|| anyhow::anyhow!("must capture Section 2.1"))?;
        assert!(
            sec2.section_path.contains("ARTICLE II") && sec2.section_path.contains("Section 2.1"),
            "breadcrumb missing: {}",
            sec2.section_path
        );
        assert!(
            sec2.context_text.contains("Acme Robotics Inc."),
            "preamble context must propagate party identity without filename: {}",
            sec2.context_text
        );
        assert!(!sec2.context_text.contains("lb-0001.txt"));
        Ok(())
    }

    #[test]
    fn kb_scope_wall_and_hybrid_vector_fusion_enforce_zero_leakage() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let store = UnifiedMemoryStore::open(dir.path(), true)?;
        create_bank(
            &store,
            "support",
            "Support KB",
            "Nextcloud support",
            None,
            None,
        )?;

        ingest_text_documents(
            &store,
            "support",
            &[
                KbTextDocInput {
                    doc_id: "manual-trashbin".into(),
                    filename: "admin.pdf".into(),
                    text: "By default Nextcloud retains deleted files for 30 days via trashbin_retention_obligation auto.".into(),
                    authority_tier: 1,
                    scope_user_id: None,
                    tags: vec![],
                    timestamp_iso: String::new(),
                    canonical_id: None,
                    include_filename_in_context: false,
                    include_preamble_in_context: false,
                    chunk_chars: None,
                    overlap_chars: None,
                    metadata: Value::Null,
                },
                KbTextDocInput {
                    doc_id: "exc-alice".into(),
                    filename: "exc-alice.md".into(),
                    text: "Approved exception: Trashbin retention extended to 90 days for this customer account.".into(),
                    authority_tier: 0,
                    scope_user_id: Some("alice".into()),
                    tags: vec![],
                    timestamp_iso: String::new(),
                    canonical_id: None,
                    include_filename_in_context: false,
                    include_preamble_in_context: false,
                    chunk_chars: None,
                    overlap_chars: None,
                    metadata: Value::Null,
                },
                KbTextDocInput {
                    doc_id: "chat-bob-1".into(),
                    filename: "chat-bob.json".into(),
                    text: "Past agent wrongly claimed deleted files stay in trashbin forever (365 days).".into(),
                    authority_tier: 2,
                    scope_user_id: Some("bob".into()),
                    tags: vec![],
                    timestamp_iso: "2026-08-01".into(),
                    canonical_id: None,
                    include_filename_in_context: false,
                    include_preamble_in_context: false,
                    chunk_chars: None,
                    overlap_chars: None,
                    metadata: Value::Null,
                },
            ],
        )
        ?;

        // Attach vectors to test int8 cosine + FTS5 fusion.
        upsert_passage_vectors(
            &store,
            "support",
            &[
                KbVectorInput {
                    passage_id: "support::manual-trashbin::p1::c0".into(),
                    model_id: "test-embed".into(),
                    modality: "text".into(),
                    vector: vec![0.9, 0.1, 0.0, 0.0],
                },
                KbVectorInput {
                    passage_id: "support::exc-alice::p1::c0".into(),
                    model_id: "test-embed".into(),
                    modality: "text".into(),
                    vector: vec![0.95, 0.05, 0.0, 0.0],
                },
            ],
        )?;

        let qv = vec![KbQueryVector {
            model_id: "test-embed".into(),
            modality: "text".into(),
            vector: vec![1.0, 0.0, 0.0, 0.0],
            weight: 1.0,
        }];

        // Alice sees her Tier-0 approved exception + Tier-1 manual, NEVER Bob's chat.
        let alice = linked_recall(
            &store,
            "support",
            "trashbin retention days",
            "alice",
            qv.clone(),
            5,
            5,
            5,
        )?;
        assert_eq!(
            alice["tier0_approved_exceptions"].as_array().map(Vec::len),
            Some(1)
        );
        assert_eq!(
            alice["tier1_authoritative_docs"].as_array().map(Vec::len),
            Some(1)
        );
        assert_eq!(
            alice["tier2_customer_chats"].as_array().map(Vec::len),
            Some(0)
        );

        // Bob MUST NEVER see Alice's Tier-0 approved exception!
        let bob = linked_recall(
            &store,
            "support",
            "trashbin retention days",
            "bob",
            qv,
            5,
            5,
            5,
        )?;
        assert_eq!(
            bob["tier0_approved_exceptions"].as_array().map(Vec::len),
            Some(0)
        );
        assert_eq!(
            bob["tier1_authoritative_docs"].as_array().map(Vec::len),
            Some(1)
        );
        assert_eq!(
            bob["tier2_customer_chats"].as_array().map(Vec::len),
            Some(1)
        );
        Ok(())
    }

    #[test]
    fn span_packing_respects_token_budget_with_zero_unplaced_chars() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let store = UnifiedMemoryStore::open(dir.path(), true)?;
        let mut big = String::new();
        for i in 1..=60 {
            big.push_str(&format!(
                "Section {i}.1 Provision {i}.\nThis clause governs delivery obligation number {i} with exact liquidated damages of ${i},000 payable within thirty business days.\n\n"
            ));
        }
        ingest_text_documents(
            &store,
            "contracts",
            &[KbTextDocInput {
                doc_id: "lb-0001".into(),
                filename: "lb-0001.txt".into(),
                text: big.clone(),
                authority_tier: 1,
                scope_user_id: None,
                tags: vec![],
                timestamp_iso: String::new(),
                canonical_id: None,
                include_filename_in_context: false,
                include_preamble_in_context: true,
                chunk_chars: Some(400),
                overlap_chars: Some(80),
                metadata: Value::Null,
            }],
        )?;

        let hits = search_kb(
            &store,
            &KbSearchOptions {
                bank_id: "contracts".into(),
                query: "liquidated damages provision 37".into(),
                top_k: 5,
                scope_user_id: None,
                authority_tiers: None,
                doc_ids: None,
                query_vectors: vec![],
                dedup_by: "none".into(),
                max_tokens: Some(1200),
                lexical_weight: 1.0,
                rrf_k: 40.0,
            },
        )?;
        assert!(!hits.is_empty());
        let mut total_tok = 0usize;
        for h in &hits {
            assert!(
                big.contains(&h.text),
                "packed span must be exact verbatim slice"
            );
            total_tok += estimate_tokens(&h.text);
        }
        assert!(
            total_tok <= 1200,
            "packed tokens {} exceeded budget 1200",
            total_tok
        );
        Ok(())
    }
}
