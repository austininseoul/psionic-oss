//! An agent session transcript as the chain of files it is kept in once it rotates (the runtime's `session_file.rs`
//! `write_rotated_file` / `retro_compact_archive` / `read_segment_chain_entries`).
//!
//! At a compaction of a transcript of 4 MiB or more, the runtime compresses the whole active `<stem>.jsonl` to
//! `<stem>/segments/NNNN.jsonl.zst` and rewrites the active file to its title slot, a `session` header stamped at the
//! rotation (`timestamp`; `prevSegment`, relative to the sessions folder; `segment`: that archive's number; `started`)
//! and copies (same ids and timestamps) of the entries it keeps, followed by the new `compaction` (stamped with the
//! header's time). Archiving an idle file (`retro_compact_archive`) copies the kept entries, the compaction and all
//! after it. Either way the copies lead the file and none is newer than its header; what follows is new. Each archived
//! file's own header names the archive before it.
//!
//! [`Chain`] resolves the files oldest to newest as the runtime does (a missing or unreadable archive is skipped with one log
//! line, never failing the read), streams their lines once (copies de-duplicated by top-level entry id, lines bounded
//! to [`LINE_MAX`]), and gives random access to an archive's decompressed bytes through an index of independently
//! compressed chunks kept under the host state dir ([`configure_index`]), never in the sessions folder.
//! Only a reader paging for a person builds an index, and only while the index folder stays under its cap and the
//! volume keeps a floor of free space; otherwise (and for every background reader) the archive is streamed.
//!
//! Paging cursors name a byte of one file of the chain: `segment << 40 | offset`, `segment` being the `segment` field
//! of the file's own header (0 before the first rotation, so an un-rotated file's cursors are its plain offsets).
//! Rotation archives the active file byte for byte, so a cursor into it stays valid once it is an archive.

use crate::error::Result;
use crate::transcript_text::parse_iso_ms;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

/// Bits of a paging cursor that hold the byte offset; the bits above hold the file's `segment`.
pub const SEGMENT_SHIFT: u32 = 40;
/// The offset bits of a paging cursor; as an offset, "the end of that file".
pub const OFFSET_MASK: u64 = (1u64 << SEGMENT_SHIFT) - 1;
/// Highest `segment` a cursor encodes while staying an exact JavaScript number (< 2^53).
const SEGMENT_MAX: u64 = (1u64 << (53 - SEGMENT_SHIFT)) - 1;
/// Decompressed bytes per compressed byte of a JSONL archive (measured: 347.7 MB from 49.0 MB at zstd level 3).
pub const ZSTD_RATIO_ESTIMATE: u64 = 7;
/// Longest line a streaming reader holds; a longer one is skipped (consumed, never buffered).
pub const LINE_MAX: usize = 32 * 1024 * 1024;
/// Default cap of the archive index folder.
pub const INDEX_DISK_DEFAULT: u64 = 256 * 1024 * 1024;

const HEADER_LINES: usize = 8;
const HEADER_BYTES: u64 = 64 * 1024;
const CHUNK_RAW_BYTES: usize = 1024 * 1024;
const CHUNK_LEVEL: i32 = 1;
/// How far into a rotated file its leading copies are looked for.
const KEPT_SCAN_BYTES: u64 = 64 * 1024 * 1024;
const INDEX_VERSION: u64 = 2;
const INDEX_CACHE_MAX: usize = 16;
const CHUNKS_CACHED: usize = 2;
/// An index is about this many tenths of its archive's size (measured: 62 MB for 49 MB).
const INDEX_SIZE_TENTHS: u64 = 13;
/// Free space an index build leaves on the volume at least: this, or 3x the archive, whichever is more.
const FREE_FLOOR: u64 = 2 * 1024 * 1024 * 1024;
const FREE_FACTOR: u64 = 3;
const TOUCH_EVERY: Duration = Duration::from_secs(60);
const LOG_TAG: &str = "[transcript-chain]";

/// The paging cursor for byte `offset` of the chain file whose header says `segment`.
pub fn encode_cursor(segment: u64, offset: u64) -> u64 {
    (segment.min(SEGMENT_MAX) << SEGMENT_SHIFT) | (offset & OFFSET_MASK)
}

/// An entry's top-level keys a reader needs (the runtime's `scan_active_branch` `Head`), borrowed from the line.
#[derive(Deserialize)]
struct Head<'a> {
    #[serde(rename = "type", borrow, default)]
    kind: Option<&'a str>,
    #[serde(borrow, default)]
    id: Option<&'a str>,
    #[serde(borrow, default)]
    timestamp: Option<&'a str>,
}

fn head(line: &[u8]) -> Option<Head<'_>> {
    serde_json::from_slice(line.trim_ascii_end()).ok()
}

/// `(type, id)` of a line that starts `{"type":"<word>","id":"<id>"`: there the `id` is provably the top-level one.
fn leading_type_and_id(line: &[u8]) -> Option<(&[u8], &str)> {
    let rest = line.strip_prefix(br#"{"type":""#)?;
    let kind_len = rest
        .iter()
        .position(|&b| !(b.is_ascii_lowercase() || b == b'_'))?;
    let (kind, rest) = rest.split_at(kind_len);
    let rest = rest.strip_prefix(br#"","id":""#)?;
    let id_len = rest.iter().position(|&b| b == b'"' || b == b'\\')?;
    if rest[id_len] != b'"' {
        return None;
    }
    Some((kind, std::str::from_utf8(&rest[..id_len]).ok()?))
}

/// An entry's own (top-level) id, wherever the runtime writes it (a `custom_message` puts it after its content and details,
/// whose nested ids are never taken), or `None` for the title slot, a `session` header, or a line without one.
pub fn entry_id(line: &[u8]) -> Option<&str> {
    if line.starts_with(br#"{"type":"session""#) || line.starts_with(br#"{"type":"title""#) {
        return None;
    }
    if let Some((_, id)) = leading_type_and_id(line) {
        return Some(id);
    }
    let h = head(line)?;
    if matches!(h.kind, Some("session" | "title")) {
        return None;
    }
    h.id
}

/// What [`read_line_capped`] read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRead {
    /// Bytes consumed (0: end of input).
    pub consumed: usize,
    /// The line ended in a newline (else it ran to the end of input).
    pub ended: bool,
    /// Longer than the cap: consumed but not kept (`buf` is empty).
    pub overlong: bool,
}

/// One line of `reader` (its newline included) into `buf`, holding at most `max` bytes of it: a longer line is read
/// through and dropped.
pub fn read_line_capped<R: BufRead + ?Sized>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max: usize,
) -> std::io::Result<LineRead> {
    buf.clear();
    let mut read = LineRead {
        consumed: 0,
        ended: false,
        overlong: false,
    };
    loop {
        let (take, ended) = {
            let avail = match reader.fill_buf() {
                Ok(a) => a,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if avail.is_empty() {
                return Ok(read);
            }
            let (take, ended) = match avail.iter().position(|&b| b == b'\n') {
                Some(nl) => (nl + 1, true),
                None => (avail.len(), false),
            };
            if !read.overlong {
                if buf.len() + take > max {
                    read.overlong = true;
                    *buf = Vec::new();
                } else {
                    buf.extend_from_slice(&avail[..take]);
                }
            }
            (take, ended)
        };
        reader.consume(take);
        read.consumed += take;
        if ended {
            read.ended = true;
            return Ok(read);
        }
    }
}

/// One file of a chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    pub path: PathBuf,
    /// The `segment` field of the file's own `session` header (0 when it has none).
    pub segment: u64,
    /// A compressed `.jsonl.zst` archive rather than the active `.jsonl`.
    pub archived: bool,
}

/// Order in which [`Chain::for_each_line`] walks the files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    OldestFirst,
    NewestFirst,
}

/// Whether reading an archive at random may build its index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// A person is paging: build the index when the folder's cap and the volume's free space allow.
    MayIndex,
    /// Use an index that exists; never build one.
    Existing,
}

/// A transcript's files, oldest first; the last is the active `.jsonl`, held open from [`Chain::open`] on, so a
/// rotation during one read can't put its offsets into the file that replaced it.
#[derive(Debug)]
pub struct Chain {
    pub links: Vec<Link>,
    active: Arc<File>,
}

impl Chain {
    /// The chain ending in `active`: just `active` until it first rotates. Errors only when `active` can't be opened.
    pub fn open(active: &Path) -> std::io::Result<Chain> {
        let file = Arc::new(File::open(active)?);
        let header = read_header(BufReader::new(PosReader::new(file.clone()))).unwrap_or_default();
        let mut links = vec![Link {
            path: active.to_path_buf(),
            segment: header.segment,
            archived: false,
        }];
        let parent = active
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let own = active.with_extension("").join("segments");
        let mut visited: HashSet<PathBuf> = HashSet::new();
        let mut want = header.prev;
        while let Some(rel) = want.take() {
            let number = segment_number(Path::new(&rel));
            let mut candidate = resolve_segment(parent, &own, &rel);
            if candidate.is_none() {
                log_once(&parent.join(&rel), "missing");
                candidate = segment_below(&own, number);
            }
            while let Some(path) = candidate.take() {
                if !visited.insert(path.clone()) {
                    break;
                }
                match archive_header(&path) {
                    Ok(h) => {
                        links.push(Link {
                            path,
                            segment: h.segment,
                            archived: true,
                        });
                        want = h.prev;
                    }
                    Err(e) => {
                        log_once(&path, &format!("unreadable ({e})"));
                        candidate = segment_below(&own, segment_number(&path));
                    }
                }
            }
        }
        links.reverse();
        Ok(Chain {
            links,
            active: file,
        })
    }

    /// Whether the transcript has rotated (has archived files).
    pub fn rotated(&self) -> bool {
        self.links.len() > 1
    }

    /// The index of the active file.
    pub fn active(&self) -> usize {
        self.links.len() - 1
    }

    /// File `index`'s lines from its start, decompressed for an archive.
    pub fn lines(&self, index: usize) -> std::io::Result<Box<dyn BufRead>> {
        let link = &self.links[index];
        if !link.archived {
            return Ok(Box::new(BufReader::with_capacity(
                64 * 1024,
                PosReader::new(self.active.clone()),
            )));
        }
        Ok(Box::new(BufReader::with_capacity(
            64 * 1024,
            zstd::stream::read::Decoder::new(File::open(&link.path)?)?,
        )))
    }

    /// Random access to file `index`'s (decompressed) bytes: `None` for an archive without a usable index under
    /// `access` (stream it instead).
    pub fn source(&self, index: usize, access: Access) -> Result<Option<Box<dyn ByteSource>>> {
        let link = &self.links[index];
        if !link.archived {
            return Ok(Some(Box::new(FileSource::shared(self.active.clone())?)));
        }
        Ok(ArchivedSource::open(&link.path, access)?.map(|s| Box::new(s) as Box<dyn ByteSource>))
    }

    /// Ids of the copies file `index` starts with (see [`KeptScan`]), streamed from its head.
    pub fn kept_ids(&self, index: usize) -> HashSet<String> {
        let mut reader = match self.lines(index) {
            Ok(r) => r.take(KEPT_SCAN_BYTES),
            Err(e) => {
                log_once(&self.links[index].path, &format!("unreadable ({e})"));
                return HashSet::new();
            }
        };
        let mut scan = KeptScan::default();
        let mut raw = Vec::new();
        while !scan.done() {
            match read_line_capped(&mut reader, &mut raw, LINE_MAX) {
                Ok(r) if r.consumed > 0 => {
                    scan.feed(&raw);
                }
                _ => break,
            }
        }
        scan.into_ids()
    }

    /// Ids the file after `index` starts with copies of: entries of file `index` a reader coming from the newer file
    /// already has. Empty for the active file.
    pub fn copied_into_next(&self, index: usize) -> HashSet<String> {
        if index + 1 < self.links.len() {
            self.kept_ids(index + 1)
        } else {
            HashSet::new()
        }
    }

    /// The file cursor `cursor` points into and the offset in it ([`OFFSET_MASK`] or more: its end). A cursor naming
    /// a segment newer than the active file's (`u64::MAX`: "from the end") is the active file's end; one naming a
    /// segment the chain lacks (its archive is gone) continues from the end of the newest older file.
    pub fn resolve_cursor(&self, cursor: u64) -> (usize, u64) {
        let active = self.active();
        let segment = cursor >> SEGMENT_SHIFT;
        let offset = cursor & OFFSET_MASK;
        if segment == self.links[active].segment {
            return (active, offset);
        }
        if segment > self.links[active].segment {
            return (active, u64::MAX);
        }
        if let Some(i) = self.links.iter().rposition(|l| l.segment == segment) {
            return (i, offset);
        }
        match self.links.iter().rposition(|l| l.segment < segment) {
            Some(i) => (i, u64::MAX),
            None => (0, 0),
        }
    }

    /// Every line of the chain (newline included; longer than [`LINE_MAX`]: skipped), each entry once: `OldestFirst`
    /// keeps an entry where it was first written (as the runtime's reader does), `NewestFirst` its newest copy. Title slots
    /// and `session` headers of every file are passed on. `f` gets the file and the line and returns false to stop. A
    /// file that can't be read is skipped with one log line.
    pub fn for_each_line(&self, order: Order, mut f: impl FnMut(&Link, &[u8]) -> bool) {
        let dedupe = self.rotated();
        let mut seen: HashSet<String> = HashSet::new();
        let indices: Vec<usize> = match order {
            Order::OldestFirst => (0..self.links.len()).collect(),
            Order::NewestFirst => (0..self.links.len()).rev().collect(),
        };
        let mut raw = Vec::new();
        for i in indices {
            let link = &self.links[i];
            let mut reader = match self.lines(i) {
                Ok(r) => r,
                Err(e) => {
                    log_once(&link.path, &format!("unreadable ({e})"));
                    continue;
                }
            };
            loop {
                let read = match read_line_capped(&mut reader, &mut raw, LINE_MAX) {
                    Ok(r) => r,
                    Err(e) => {
                        log_once(&link.path, &format!("unreadable ({e})"));
                        break;
                    }
                };
                if read.consumed == 0 {
                    break;
                }
                if read.overlong {
                    continue;
                }
                if dedupe
                    && let Some(id) = entry_id(&raw)
                    && !seen.insert(id.to_owned())
                {
                    continue;
                }
                if !f(link, &raw) {
                    return;
                }
            }
        }
    }

    /// The offset of the first line of file `index` whose entry is one of `ids`, by one streaming pass.
    pub fn find_entry(&self, index: usize, ids: &[&str]) -> Option<u64> {
        self.find_entry_with_id(index, ids).map(|(at, _)| at)
    }

    /// The offset and matched id of the first line of file `index` whose entry is one of `ids`, by one streaming pass.
    pub(crate) fn find_entry_with_id(&self, index: usize, ids: &[&str]) -> Option<(u64, String)> {
        let mut reader = self.lines(index).ok()?;
        let mut raw = Vec::new();
        let mut at = 0u64;
        loop {
            let read = read_line_capped(&mut reader, &mut raw, LINE_MAX).ok()?;
            if read.consumed == 0 {
                return None;
            }
            if !read.overlong
                && let Some(id) = entry_id(&raw).filter(|id| ids.contains(id))
            {
                return Some((at, id.to_owned()));
            }
            at += read.consumed as u64;
        }
    }

    /// Up to `budget` bytes of the archived files' newest whole lines, oldest first, without the copies the next file
    /// holds: what precedes the active file when only a tail of the transcript is wanted. Streams (never indexes).
    pub fn archived_tail(&self, budget: u64) -> Vec<u8> {
        let mut parts: Vec<Vec<u8>> = Vec::new();
        let mut left = budget;
        for i in (0..self.active()).rev() {
            if left == 0 {
                break;
            }
            let link = &self.links[i];
            let mut reader = match self.lines(i) {
                Ok(r) => r,
                Err(e) => {
                    log_once(&link.path, &format!("unreadable ({e})"));
                    continue;
                }
            };
            let skip = self.copied_into_next(i);
            let mut window: VecDeque<Vec<u8>> = VecDeque::new();
            let mut held = 0u64;
            let mut raw = Vec::new();
            loop {
                let read = match read_line_capped(&mut reader, &mut raw, LINE_MAX) {
                    Ok(r) => r,
                    Err(e) => {
                        log_once(&link.path, &format!("unreadable ({e})"));
                        break;
                    }
                };
                if read.consumed == 0 {
                    break;
                }
                if read.overlong
                    || raw.len() as u64 > left
                    || entry_id(&raw).is_some_and(|id| skip.contains(id))
                {
                    continue;
                }
                if raw.last() != Some(&b'\n') {
                    raw.push(b'\n');
                }
                held += raw.len() as u64;
                window.push_back(std::mem::take(&mut raw));
                while held > left
                    && let Some(front) = window.pop_front()
                {
                    held -= front.len() as u64;
                }
            }
            left -= held;
            parts.push(window.into_iter().flatten().collect());
        }
        parts.reverse();
        parts.concat()
    }
}

/// Watches a file's first lines for the copies a rotated file starts with: while its `session` header names a
/// `prevSegment`, the leading entries stamped no later than the header (with no time: those before the first
/// `compaction`) are copies of entries the archive before it holds.
#[derive(Debug, Default)]
pub struct KeptScan {
    /// The rotated header was seen (and when it was stamped).
    rotated_at: Option<Option<i64>>,
    seen_compaction: bool,
    done: bool,
    ids: Vec<String>,
}

impl KeptScan {
    /// Feeds the next line; true when it is a copy.
    pub fn feed(&mut self, line: &[u8]) -> bool {
        if self.done {
            return false;
        }
        if line.starts_with(br#"{"type":"session""#) {
            let header = serde_json::from_slice::<Value>(line.trim_ascii_end()).ok();
            let rotated = header
                .as_ref()
                .is_some_and(|h| h.get("prevSegment").is_some());
            self.done = !rotated;
            self.rotated_at = rotated.then(|| {
                header
                    .as_ref()
                    .and_then(|h| h.get("timestamp"))
                    .and_then(Value::as_str)
                    .and_then(parse_iso_ms)
            });
            return false;
        }
        if line.starts_with(br#"{"type":"title""#) {
            return false;
        }
        let Some(rotated_at) = self.rotated_at else {
            return false;
        };
        let Some(h) = head(line) else {
            self.done = true;
            return false;
        };
        let at = h.timestamp.and_then(parse_iso_ms);
        let copy = match (at, rotated_at) {
            (Some(at), Some(rotated_at)) => at <= rotated_at,
            _ => !self.seen_compaction,
        };
        if !copy {
            self.done = true;
            return false;
        }
        self.seen_compaction |= h.kind == Some("compaction");
        if let Some(id) = h.id {
            self.ids.push(id.to_owned());
        }
        true
    }

    /// Past the copies (or not a rotated file): nothing more to collect.
    pub fn done(&self) -> bool {
        self.done
    }

    pub fn into_ids(self) -> HashSet<String> {
        self.ids.into_iter().collect()
    }
}

#[derive(Debug, Default)]
struct Header {
    prev: Option<String>,
    segment: u64,
}

/// The `session` header among a file's first lines (none: default).
fn read_header(reader: impl BufRead) -> std::io::Result<Header> {
    let mut reader = reader.take(HEADER_BYTES);
    let mut raw = Vec::new();
    for _ in 0..HEADER_LINES {
        raw.clear();
        if reader.read_until(b'\n', &mut raw)? == 0 {
            break;
        }
        let Ok(v) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        if v.get("type").and_then(Value::as_str) == Some("session") {
            return Ok(Header {
                prev: v
                    .get("prevSegment")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                segment: v.get("segment").and_then(Value::as_u64).unwrap_or(0),
            });
        }
    }
    Ok(Header::default())
}

fn archive_header(path: &Path) -> std::io::Result<Header> {
    let decoder = zstd::stream::read::Decoder::new(File::open(path)?)?;
    read_header(BufReader::new(decoder))
}

/// `rel` (a `prevSegment`) under the sessions folder, else its file name in the file's own segments folder.
fn resolve_segment(parent: &Path, own: &Path, rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    if p.as_os_str().is_empty()
        || p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return None;
    }
    let direct = parent.join(p);
    if direct.is_file() {
        return Some(direct);
    }
    let local = own.join(p.file_name()?);
    local.is_file().then_some(local)
}

/// `NNNN` of `NNNN.jsonl.zst`.
fn segment_number(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    let digits: String = name.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// The newest archive in `own` numbered below `number`: where the chain goes on past a missing one.
fn segment_below(own: &Path, number: Option<u64>) -> Option<PathBuf> {
    let number = number?;
    std::fs::read_dir(own)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.to_str().is_some_and(|s| s.ends_with(".jsonl.zst")) && p.is_file())
        .filter_map(|p| segment_number(&p).filter(|&n| n < number).map(|n| (n, p)))
        .max_by_key(|(n, _)| *n)
        .map(|(_, p)| p)
}

static LOGGED: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

/// Logs that segment `path` can't be read, once per process.
pub fn log_once(path: &Path, what: &str) {
    let first = LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(path.to_path_buf());
    if first {
        eprintln!(
            "{LOG_TAG} transcript segment {} is {what}: reading the rest of the chain without it",
            path.display()
        );
    }
}

/// Whether segment `path` was already found missing or unreadable (and logged).
pub fn logged(path: &Path) -> bool {
    LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains(path)
}

/// Logs a note about archive `path` once per process (keyed by the note's kind).
fn note_once(kind: &str, path: &Path, what: &str) {
    let first = LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(Path::new(kind).join(path.strip_prefix("/").unwrap_or(path)));
    if first {
        eprintln!("{LOG_TAG} {}: {what}", path.display());
    }
}

// ── Random Access ────────────────────────────────────────────────────────────

/// Reads a shared open file from a position of its own (`pread`), so clones never move each other.
struct PosReader {
    file: Arc<File>,
    pos: u64,
}

impl PosReader {
    fn new(file: Arc<File>) -> Self {
        Self { file, pos: 0 }
    }
}

impl Read for PosReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = crate::fs_util::read_at(&self.file, buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Bytes of a file (an archive: decompressed) read at any offset.
pub trait ByteSource {
    fn size(&self) -> u64;
    /// `len` bytes from `pos` (fewer at the end).
    fn read_at(&mut self, pos: u64, len: usize) -> std::io::Result<Vec<u8>>;
}

/// A plain file.
pub struct FileSource {
    file: Arc<File>,
    size: u64,
}

impl FileSource {
    pub fn from_file(file: File) -> std::io::Result<Self> {
        Self::shared(Arc::new(file))
    }

    fn shared(file: Arc<File>) -> std::io::Result<Self> {
        let size = file.metadata()?.len();
        Ok(Self { file, size })
    }
}

impl ByteSource for FileSource {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&mut self, pos: u64, len: usize) -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(len);
        PosReader {
            file: self.file.clone(),
            pos,
        }
        .take(len as u64)
        .read_to_end(&mut buf)?;
        Ok(buf)
    }
}

/// Where an archive's decompressed bytes are, chunk by chunk, in its sidecar.
#[derive(Debug)]
pub struct SegmentIndex {
    key: String,
    idx: PathBuf,
    data: PathBuf,
    raw_len: u64,
    /// `[raw offset, offset in the sidecar, compressed length]`, by raw offset.
    chunks: Vec<[u64; 3]>,
    touched: Mutex<Instant>,
}

impl SegmentIndex {
    /// Decompressed size of the archive.
    pub fn raw_len(&self) -> u64 {
        self.raw_len
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Marks the index used (its files' mtimes: the folder is trimmed least recently used first).
    fn touch(&self, force: bool) {
        let mut touched = self.touched.lock().unwrap_or_else(PoisonError::into_inner);
        if !force && touched.elapsed() < TOUCH_EVERY {
            return;
        }
        *touched = Instant::now();
        let now = SystemTime::now();
        for p in [&self.idx, &self.data] {
            if let Ok(f) = File::options().write(true).open(p) {
                let _ = f.set_modified(now);
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct IndexFile {
    v: u64,
    size: u64,
    raw_len: u64,
    chunks: Vec<[u64; 3]>,
}

/// An archive's decompressed bytes, read through its index a chunk at a time (the newest two chunks kept).
pub struct ArchivedSource {
    index: Arc<SegmentIndex>,
    data: File,
    cached: Vec<(usize, Vec<u8>)>,
}

impl ArchivedSource {
    /// `None`: no index under `access` (stream the archive). An index whose sidecar went (trimmed) is forgotten and
    /// built again.
    pub fn open(path: &Path, access: Access) -> Result<Option<Self>> {
        for _ in 0..2 {
            let Some(index) = segment_index(path, access)? else {
                return Ok(None);
            };
            match File::open(&index.data) {
                Ok(data) => {
                    return Ok(Some(Self {
                        index,
                        data,
                        cached: Vec::new(),
                    }));
                }
                Err(_) => forget_index(&index.key),
            }
        }
        Ok(None)
    }

    fn chunk(&mut self, i: usize) -> std::io::Result<usize> {
        if let Some(at) = self.cached.iter().position(|(n, _)| *n == i) {
            return Ok(at);
        }
        let [raw, comp, len] = self.index.chunks[i];
        let raw_end = self
            .index
            .chunks
            .get(i + 1)
            .map_or(self.index.raw_len, |c| c[0]);
        let mut packed = vec![0u8; usize::try_from(len).unwrap_or(0)];
        self.data.seek(SeekFrom::Start(comp))?;
        self.data.read_exact(&mut packed)?;
        let bytes = zstd::bulk::decompress(&packed, usize::try_from(raw_end - raw).unwrap_or(0))?;
        if self.cached.len() >= CHUNKS_CACHED {
            self.cached.remove(0);
        }
        self.cached.push((i, bytes));
        Ok(self.cached.len() - 1)
    }
}

impl ByteSource for ArchivedSource {
    fn size(&self) -> u64 {
        self.index.raw_len
    }

    fn read_at(&mut self, pos: u64, len: usize) -> std::io::Result<Vec<u8>> {
        let end = pos.saturating_add(len as u64).min(self.index.raw_len);
        let mut out = Vec::with_capacity(usize::try_from(end.saturating_sub(pos)).unwrap_or(0));
        let mut at = pos;
        while at < end {
            let i = self.index.chunks.partition_point(|c| c[0] <= at);
            let Some(i) = i.checked_sub(1) else { break };
            let start = self.index.chunks[i][0];
            let slot = self.chunk(i)?;
            let bytes = &self.cached[slot].1;
            let from = usize::try_from(at - start).unwrap_or(usize::MAX);
            if from >= bytes.len() {
                break;
            }
            let take = (bytes.len() - from).min(usize::try_from(end - at).unwrap_or(usize::MAX));
            out.extend_from_slice(&bytes[from..from + take]);
            at += take as u64;
        }
        Ok(out)
    }
}

/// Free bytes on the volume holding a path.
pub type FreeSpace = fn(&Path) -> Option<u64>;

/// Where archive indexes are kept and how much room they may take.
#[derive(Debug, Clone)]
pub struct IndexConfig {
    /// Host state dir (default: the system temp dir).
    pub dir: PathBuf,
    /// Cap of the index folder.
    pub max_bytes: u64,
    /// Free space on the folder's volume (none: no build is ever made).
    pub free_space: Option<FreeSpace>,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            dir: std::env::temp_dir().join("psionic-transcript-segments"),
            max_bytes: INDEX_DISK_DEFAULT,
            free_space: None,
        }
    }
}

static CONFIG: LazyLock<Mutex<IndexConfig>> = LazyLock::new(|| Mutex::new(IndexConfig::default()));

#[cfg(test)]
thread_local! {
    static TEST_CONFIG: std::cell::RefCell<Option<IndexConfig>> = const { std::cell::RefCell::new(None) };
}

/// Sets where archive indexes go, their cap, and how free space is measured.
pub fn configure_index(config: IndexConfig) {
    *CONFIG.lock().unwrap_or_else(PoisonError::into_inner) = config;
}

fn index_config() -> IndexConfig {
    #[cfg(test)]
    if let Some(c) = TEST_CONFIG.with(|c| c.borrow().clone()) {
        return c;
    }
    CONFIG
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// FNV-1a: a stable short name.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

type IndexCache = Vec<(String, Arc<SegmentIndex>)>;
static INDEX_CACHE: LazyLock<Mutex<IndexCache>> = LazyLock::new(|| Mutex::new(Vec::new()));
static INDEX_BUILD: Mutex<()> = Mutex::new(());

fn cached_index(key: &str) -> Option<Arc<SegmentIndex>> {
    let mut cache = INDEX_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    let at = cache.iter().position(|(k, _)| k == key)?;
    let hit = cache.remove(at);
    let index = hit.1.clone();
    cache.push(hit);
    Some(index)
}

fn remember_index(index: Arc<SegmentIndex>) {
    let mut cache = INDEX_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    cache.retain(|(k, _)| *k != index.key);
    if cache.len() >= INDEX_CACHE_MAX {
        cache.remove(0);
    }
    cache.push((index.key.clone(), index));
}

fn forget_index(key: &str) {
    INDEX_CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|(k, _)| k != key);
}

/// The index of archive `path`: cached, read from its sidecar, or (under [`Access::MayIndex`], room allowing) built
/// in one pass. An archive never changes once written; it is known by device, inode and size, so the hardlinked copy
/// a forked session holds shares its index. `None`: no index (stream the archive).
pub fn segment_index(path: &Path, access: Access) -> Result<Option<Arc<SegmentIndex>>> {
    let meta = std::fs::metadata(path)?;
    let size = meta.len();
    let config = index_config();
    let file_id = crate::fs_util::file_identity(&meta);
    let key = format!(
        "{:016x}-{size}",
        fnv1a(
            format!(
                "{}\u{0}{}\u{0}{}",
                config.dir.display(),
                file_id.dev,
                file_id.ino
            )
            .as_bytes(),
        )
    );
    if let Some(index) = cached_index(&key) {
        index.touch(false);
        return Ok(Some(index));
    }
    let _build = INDEX_BUILD.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(index) = cached_index(&key) {
        return Ok(Some(index));
    }
    let idx = config.dir.join(format!("{key}.idx"));
    let data = config.dir.join(format!("{key}.chunks"));
    let file = match load_index(&idx, &data, size) {
        Some(file) => file,
        None => {
            if access == Access::Existing || !room_for_index(path, size, &config) {
                return Ok(None);
            }
            build_index(path, &config, &idx, &data, size)?
        }
    };
    let index = Arc::new(SegmentIndex {
        key,
        idx,
        data,
        raw_len: file.raw_len,
        chunks: file.chunks,
        touched: Mutex::new(Instant::now()),
    });
    index.touch(true);
    remember_index(index.clone());
    Ok(Some(index))
}

/// Whether an index of a `size`-byte archive fits the folder's cap and leaves the volume its free-space floor.
fn room_for_index(path: &Path, size: u64, config: &IndexConfig) -> bool {
    let want = size.saturating_mul(INDEX_SIZE_TENTHS) / 10;
    if want > config.max_bytes {
        note_once(
            "too-large",
            path,
            "its index would not fit the index cache: streaming it",
        );
        return false;
    }
    let floor = FREE_FLOOR.max(size.saturating_mul(FREE_FACTOR));
    let probe = if config.dir.exists() {
        config.dir.clone()
    } else {
        config
            .dir
            .ancestors()
            .find(|p| p.exists())
            .map_or_else(|| config.dir.clone(), Path::to_path_buf)
    };
    match config.free_space.and_then(|f| f(&probe)) {
        Some(free) if free.saturating_sub(want) >= floor => true,
        _ => {
            note_once(
                "low-disk",
                path,
                "too little free disk for its index: streaming it",
            );
            false
        }
    }
}

fn load_index(idx: &Path, data: &Path, size: u64) -> Option<IndexFile> {
    let file: IndexFile = serde_json::from_slice(&std::fs::read(idx).ok()?).ok()?;
    let data_len = std::fs::metadata(data).ok()?.len();
    let want_len = file.chunks.last().map_or(0, |c| c[1] + c[2]);
    (file.v == INDEX_VERSION && file.size == size && data_len == want_len).then_some(file)
}

/// One pass over the archive: its decompressed bytes re-compressed as independent ~1 MiB chunks into `data`.
fn build_index(
    path: &Path,
    config: &IndexConfig,
    idx: &Path,
    data: &Path,
    size: u64,
) -> Result<IndexFile> {
    std::fs::create_dir_all(&config.dir)?;
    let tmp_data = data.with_extension(format!("chunks.{}.tmp", std::process::id()));
    let tmp_idx = idx.with_extension(format!("idx.{}.tmp", std::process::id()));
    let built = (|| -> Result<IndexFile> {
        let mut reader = zstd::stream::read::Decoder::new(File::open(path)?)?;
        let mut out = BufWriter::new(File::create(&tmp_data)?);
        let mut compressor = zstd::bulk::Compressor::new(CHUNK_LEVEL)?;
        let mut buf = vec![0u8; CHUNK_RAW_BYTES];
        let mut chunks: Vec<[u64; 3]> = Vec::new();
        let (mut raw_at, mut comp_at) = (0u64, 0u64);
        loop {
            let mut filled = 0;
            while filled < buf.len() {
                match reader.read(&mut buf[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e.into()),
                }
            }
            if filled == 0 {
                break;
            }
            let packed = compressor.compress(&buf[..filled])?;
            out.write_all(&packed)?;
            chunks.push([raw_at, comp_at, packed.len() as u64]);
            raw_at += filled as u64;
            comp_at += packed.len() as u64;
        }
        out.into_inner().map_err(|e| e.into_error())?;
        let file = IndexFile {
            v: INDEX_VERSION,
            size,
            raw_len: raw_at,
            chunks,
        };
        std::fs::write(&tmp_idx, serde_json::to_vec(&file)?)?;
        std::fs::rename(&tmp_data, data)?;
        std::fs::rename(&tmp_idx, idx)?;
        Ok(file)
    })();
    if built.is_err() {
        let _ = std::fs::remove_file(&tmp_data);
        let _ = std::fs::remove_file(&tmp_idx);
    }
    let file = built?;
    trim_index_dir(&config.dir, config.max_bytes, data);
    Ok(file)
}

/// Keeps the index folder under `max`: the least recently used indexes go (never `keep`).
fn trim_index_dir(dir: &Path, max: u64, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            meta.is_file().then(|| {
                (
                    meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    meta.len(),
                    e.path(),
                )
            })
        })
        .collect();
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    if total <= max {
        return;
    }
    files.sort_by_key(|(at, _, _)| *at);
    for (_, len, path) in files {
        if total <= max {
            break;
        }
        if path == keep || path.with_extension("chunks") == keep {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript_pages::{OlderAsk, OlderEntries, read_older_entries};
    use crate::transcript_search::{TranscriptSearchDb, TranscriptSearchRequest};
    use crate::transcript_text::{dual_session_dirs, parse_iso_ms};
    use anyhow::Context as _;
    use serde_json::json;
    use std::cell::Cell;

    const SID: &str = "01a14332-a80f-7000-932b-42e9a59c7ff8";
    const STEM: &str = "2026-10-16T05-32-35-727Z_01a14332-a80f-7000-932b-42e9a59c7ff8";
    const SID2: &str = "01a14332-a80f-7000-932b-42e9a59c7ff9";
    const STEM2: &str = "2026-12-06T02-00-00-000Z_01a14332-a80f-7000-932b-42e9a59c7ff9";

    fn ts(n: usize) -> String {
        format!(
            "2026-12-01T{:02}:{:02}:{:02}.000Z",
            n / 3600,
            n / 60 % 60,
            n % 60
        )
    }

    /// Just after message `n` (a rotation's or compaction's stamp).
    fn ts_after(n: usize, millis: u32) -> String {
        ts(n).replace(".000Z", &format!(".{millis:03}Z"))
    }

    /// Entry `n` as the runtime writes it, cycling through its shapes: a prompt (`message` user, or `custom_message`
    /// collab-prompt whose id follows 300+ bytes of content), an assistant reply, a `scheduled-task` whose details
    /// carry the task's own nested ids, and a `custom` tool record whose data carries a nested id.
    fn entry(n: usize, text: &str) -> Value {
        let id = format!("m{n}");
        let parent = n.checked_sub(1).map(|p| format!("m{p}"));
        let runtime = json!({ "version": "0.1.18" });
        match n % 4 {
            0 if n.is_multiple_of(8) => json!({
                "type": "message", "id": id, "parentId": parent, "timestamp": ts(n), "runtime": runtime,
                "message": { "role": "user", "content": [{ "type": "text", "text": text }], "attribution": "user", "timestamp": 0 },
            }),
            0 => json!({
                "type": "custom_message", "customType": "collab-prompt",
                "content": format!("{text} {}", "x".repeat(300)), "display": true,
                "details": { "from": "Austin" }, "attribution": "user",
                "id": id, "parentId": parent, "timestamp": ts(n), "runtime": runtime,
            }),
            1 => json!({
                "type": "message", "id": id, "parentId": parent, "timestamp": ts(n), "runtime": runtime,
                "message": { "role": "assistant", "content": [{ "type": "text", "text": text }], "stopReason": "stop" },
            }),
            2 => json!({
                "type": "custom_message", "customType": "scheduled-task", "content": format!("[Scheduled task fired] {text}"),
                "display": true,
                "details": { "task": { "id": "task_shared", "name": "Heartbeat: check" }, "result": { "id": "task_shared", "ok": true } },
                "attribution": "agent", "id": id, "parentId": parent, "timestamp": ts(n), "runtime": runtime,
            }),
            _ => json!({
                "type": "custom", "customType": "tool_execution_start",
                "data": { "toolCallId": format!("call_{n}"), "id": format!("nested-{n}"), "intent": text },
                "id": id, "parentId": parent, "timestamp": ts(n), "runtime": runtime,
            }),
        }
    }

    fn lines(entries: &[Value]) -> String {
        entries.iter().map(|e| format!("{e}\n")).collect()
    }

    fn title_and_header(header: Value) -> String {
        format!(
            "{}\n{header}\n",
            json!({"type": "title", "v": 1, "title": "Nik", "pad": "  "})
        )
    }

    /// A sessions folder holding one transcript of entries `0..n` ("msg N", or `texts[N]`).
    struct Fixture {
        dir: tempfile::TempDir,
        sessions: PathBuf,
        active: PathBuf,
        next: Cell<usize>,
        texts: Vec<(usize, String)>,
    }

    impl Fixture {
        fn new(n: usize, texts: &[(usize, &str)]) -> anyhow::Result<Self> {
            let dir = tempfile::tempdir()?;
            let sessions = dual_session_dirs(dir.path()).swap_remove(0);
            let folder = sessions.join("-Code-demo-app");
            std::fs::create_dir_all(&folder)?;
            let active = folder.join(format!("{STEM}.jsonl"));
            std::fs::write(
                &active,
                title_and_header(json!({
                    "type": "session", "version": 3, "id": SID, "timestamp": "2026-10-16T05:32:35.727Z",
                    "cwd": "/workspace/demo-app",
                })),
            )?;
            let fx = Self {
                dir,
                sessions,
                active,
                next: Cell::new(0),
                texts: texts.iter().map(|(i, t)| (*i, (*t).to_owned())).collect(),
            };
            fx.append(n)?;
            Ok(fx)
        }

        fn text(&self, n: usize) -> String {
            self.texts
                .iter()
                .find(|(i, _)| *i == n)
                .map_or_else(|| format!("msg {n}"), |(_, t)| t.clone())
        }

        /// Appends entries up to (not including) `to`.
        fn append(&self, to: usize) -> anyhow::Result<()> {
            let from = self.next.replace(to);
            let entries: Vec<Value> = (from..to).map(|i| entry(i, &self.text(i))).collect();
            let mut f = File::options().append(true).open(&self.active)?;
            f.write_all(lines(&entries).as_bytes())?;
            Ok(())
        }

        fn write_line(&self, v: &Value) -> anyhow::Result<()> {
            let mut f = File::options().append(true).open(&self.active)?;
            f.write_all(format!("{v}\n").as_bytes())?;
            Ok(())
        }

        /// A compaction written in place (no rotation), keeping the newest `keep` entries.
        fn compact_in_place(&self, id: &str, keep: usize) -> anyhow::Result<()> {
            let last = self.next.get() - 1;
            self.write_line(&json!({
                "type": "compaction", "id": id, "parentId": format!("m{last}"), "timestamp": ts_after(last, 250),
                "summary": format!("summary {id}"), "firstKeptEntryId": format!("m{}", last + 1 - keep),
            }))
        }

        fn entries(&self) -> anyhow::Result<Vec<Value>> {
            Ok(std::fs::read(&self.active)?
                .split(|&b| b == b'\n')
                .filter_map(|l| serde_json::from_slice::<Value>(l).ok())
                .filter(|v| v["type"] != "title" && v["type"] != "session")
                .collect())
        }

        /// The runtime's rotation: the whole file to the next archive, then a new active file of the rotated header (stamped
        /// now), `copies` (re-parented) and `compaction` when one is given.
        fn rotate_with(
            &self,
            mut copies: Vec<Value>,
            compaction: Option<&str>,
        ) -> anyhow::Result<PathBuf> {
            let bytes = std::fs::read(&self.active)?;
            let next = read_header(&bytes[..])?.segment + 1;
            let segments = self.active.with_extension("").join("segments");
            std::fs::create_dir_all(&segments)?;
            let archive = segments.join(format!("{next:04}.jsonl.zst"));
            std::fs::write(&archive, zstd::stream::encode_all(&bytes[..], 3)?)?;
            let now = ts_after(self.next.get() - 1, 500);
            let mut prev: Option<String> = None;
            for e in &mut copies {
                e["parentId"] = json!(prev);
                prev = e["id"].as_str().map(str::to_owned);
            }
            let mut out = title_and_header(json!({
                "type": "session", "version": 3, "id": SID, "timestamp": now,
                "cwd": "/workspace/demo-app", "prevSegment": format!("{STEM}/segments/{next:04}.jsonl.zst"),
                "runtime": { "version": "0.1.18" }, "segment": next, "started": "2026-10-16T05:32:35.727Z",
            }));
            out.push_str(&lines(&copies));
            if let Some(id) = compaction {
                out.push_str(&lines(&[json!({
                    "type": "compaction", "id": id, "parentId": prev, "timestamp": now,
                    "summary": format!("summary {id}"), "firstKeptEntryId": copies[0]["id"],
                })]));
            }
            // The runtime writes the new active file beside it and renames it over the old one.
            let tmp = self.active.with_extension("jsonl.tmp");
            std::fs::write(&tmp, out)?;
            std::fs::rename(&tmp, &self.active)?;
            Ok(archive)
        }

        /// At a compaction (`write_rotated_file`): copies of the newest `keep` entries, then the new compaction.
        fn rotate(&self, keep: usize, compaction: &str) -> anyhow::Result<PathBuf> {
            let all = self.entries()?;
            self.rotate_with(all[all.len() - keep..].to_vec(), Some(compaction))
        }

        /// `retro_compact_archive`: copies of the newest compaction's kept entries, the compaction, and all after it.
        fn rotate_retro(&self) -> anyhow::Result<PathBuf> {
            let all = self.entries()?;
            let at = all
                .iter()
                .rposition(|e| e["type"] == "compaction")
                .context("value is missing")?;
            let kept = all[at]["firstKeptEntryId"].clone();
            let from = all
                .iter()
                .position(|e| e["id"] == kept)
                .context("value is missing")?;
            self.rotate_with(all[from..].to_vec(), None)
        }

        fn page(&self, ask: OlderAsk<'_>) -> anyhow::Result<OlderEntries> {
            read_older_entries(&self.active, ask)?.context("transcript is missing")
        }

        /// Every page from `first` on: the ids, oldest first, and the pages.
        fn page_all(&self, first: OlderAsk<'_>) -> anyhow::Result<(Vec<String>, Vec<Vec<Value>>)> {
            let mut page = self.page(first)?;
            let mut pages = Vec::new();
            loop {
                pages.push(page.entries.clone());
                if !page.more {
                    break;
                }
                page = self.page(OlderAsk::Cursor(page.cursor))?;
            }
            let ids = pages
                .iter()
                .rev()
                .flatten()
                .filter_map(|e| e["id"].as_str().map(str::to_owned))
                .collect();
            Ok((ids, pages))
        }

        fn index_dir(&self) -> PathBuf {
            self.dir.path().join("index")
        }

        /// Indexes for this test's archives, in this fixture's own folder, with room to build.
        fn indexing(&self) -> IndexGuard {
            use_index(self.index_dir(), u64::MAX, Some(plenty))
        }

        fn index_files(&self) -> usize {
            std::fs::read_dir(self.index_dir()).map_or(0, |d| {
                d.flatten()
                    .filter(|e| e.path().extension().is_some_and(|x| x == "idx"))
                    .count()
            })
        }

        fn index_bytes(&self) -> u64 {
            std::fs::read_dir(self.index_dir()).map_or(0, |d| {
                d.flatten()
                    .filter_map(|e| e.metadata().ok())
                    .map(|m| m.len())
                    .sum()
            })
        }
    }

    fn plenty(_: &Path) -> Option<u64> {
        Some(u64::MAX / 4)
    }

    fn nothing_free(_: &Path) -> Option<u64> {
        Some(0)
    }

    /// This thread's index configuration until dropped.
    struct IndexGuard;

    impl Drop for IndexGuard {
        fn drop(&mut self) {
            TEST_CONFIG.with(|c| *c.borrow_mut() = None);
        }
    }

    fn use_index(dir: PathBuf, max_bytes: u64, free_space: Option<FreeSpace>) -> IndexGuard {
        TEST_CONFIG.with(|c| {
            *c.borrow_mut() = Some(IndexConfig {
                dir,
                max_bytes,
                free_space,
            });
        });
        IndexGuard
    }

    fn ids(range: std::ops::Range<usize>) -> Vec<String> {
        range.map(|i| format!("m{i}")).collect()
    }

    fn chain_ids(chain: &Chain, order: Order) -> Vec<String> {
        let mut got = Vec::new();
        chain.for_each_line(order, |_, line| {
            if let Some(id) = entry_id(line) {
                got.push(id.to_owned());
            }
            true
        });
        got
    }

    fn assert_once(ids: &[String]) {
        let mut seen = HashSet::new();
        let twice: Vec<&String> = ids.iter().filter(|id| !seen.insert(*id)).collect();
        assert!(twice.is_empty(), "read twice: {twice:?}");
    }

    /// `0001` holds m0..m299; `0002` the copies m280..m299, c1, m300..m599; the active file the copies m580..m599, c2,
    /// m600..m699.
    fn twice_rotated(texts: &[(usize, &str)]) -> anyhow::Result<Fixture> {
        let fx = Fixture::new(300, texts)?;
        fx.rotate(20, "c1")?;
        fx.append(600)?;
        fx.rotate(20, "c2")?;
        fx.append(700)?;
        Ok(fx)
    }

    fn every_id() -> Vec<String> {
        let mut want = ids(0..300);
        want.push("c1".into());
        want.extend(ids(300..600));
        want.push("c2".into());
        want.extend(ids(600..700));
        want
    }

    #[test]
    fn entry_id_reads_the_top_level_id_of_runtime_lines() {
        for n in 0..8 {
            let line = format!("{}\n", entry(n, "hello"));
            assert_eq!(
                entry_id(line.as_bytes()),
                Some(format!("m{n}").as_str()),
                "{line}"
            );
        }
        let irc = json!({
            "type": "custom_message", "customType": "irc:incoming", "content": "hi", "display": true,
            "details": { "id": "irc-1", "from": "Main", "message": "hi" }, "attribution": "agent",
            "id": "m-661ed169e79aede5126", "parentId": "m-1", "timestamp": ts(1),
        });
        assert_eq!(
            entry_id(irc.to_string().as_bytes()),
            Some("m-661ed169e79aede5126")
        );
        let compaction = json!({ "type": "compaction", "id": "m-2", "parentId": "m-1", "timestamp": ts(2), "summary": "s" });
        assert_eq!(entry_id(compaction.to_string().as_bytes()), Some("m-2"));
        let header = json!({ "type": "session", "version": 3, "id": SID, "timestamp": ts(0) });
        assert_eq!(entry_id(header.to_string().as_bytes()), None);
        let title = json!({ "type": "title", "v": 1, "title": "x" });
        assert_eq!(entry_id(title.to_string().as_bytes()), None);
        let no_id = json!({ "type": "custom", "data": { "id": "nested" } });
        assert_eq!(entry_id(no_id.to_string().as_bytes()), None);
    }

    #[test]
    fn lines_are_bounded() -> anyhow::Result<()> {
        let text = format!("short\n{}\nafter\nend", "y".repeat(5000));
        let mut reader = BufReader::with_capacity(64, text.as_bytes());
        let mut buf = Vec::new();
        let first = read_line_capped(&mut reader, &mut buf, 1000)?;
        assert_eq!(
            (first.consumed, first.ended, first.overlong, buf.as_slice()),
            (6, true, false, &b"short\n"[..])
        );
        let long = read_line_capped(&mut reader, &mut buf, 1000)?;
        assert_eq!(
            (long.consumed, long.ended, long.overlong),
            (5001, true, true)
        );
        assert!(
            buf.is_empty() && buf.capacity() <= 1000,
            "an overlong line is never held"
        );
        read_line_capped(&mut reader, &mut buf, 1000)?;
        assert_eq!(buf, b"after\n");
        let last = read_line_capped(&mut reader, &mut buf, 1000)?;
        assert_eq!((last.ended, buf.as_slice()), (false, &b"end"[..]));
        assert_eq!(read_line_capped(&mut reader, &mut buf, 1000)?.consumed, 0);
        Ok(())
    }

    #[test]
    fn chain_reads_oldest_to_newest_once() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let chain = Chain::open(&fx.active)?;
        assert_eq!(
            chain
                .links
                .iter()
                .map(|l| (l.segment, l.archived))
                .collect::<Vec<_>>(),
            vec![(0, true), (1, true), (2, false)]
        );
        assert_eq!(chain_ids(&chain, Order::OldestFirst), every_id());
        let mut newest_first = chain_ids(&chain, Order::NewestFirst);
        assert_once(&newest_first);
        newest_first.sort();
        let mut want = every_id();
        want.sort();
        assert_eq!(newest_first, want);
        Ok(())
    }

    #[test]
    fn paging_walks_from_the_active_file_through_both_segments() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let mut by_mode = Vec::new();
        for indexed in [true, false] {
            let _index = indexed.then(|| fx.indexing());
            // The newest page is the active file alone (copies, c2, m600..m699), handing on to the newest archive.
            let first = fx.page(OlderAsk::Cursor(u64::MAX))?;
            let first_ids: Vec<&str> = first
                .entries
                .iter()
                .filter_map(|e| e["id"].as_str())
                .collect();
            assert_eq!(first_ids.len(), 121);
            assert_eq!(first_ids.first(), Some(&"m580"));
            assert_eq!(first_ids.last(), Some(&"m699"));
            assert_eq!(
                (first.more, first.cursor),
                (true, encode_cursor(1, OFFSET_MASK))
            );
            let (all, pages) = fx.page_all(OlderAsk::Cursor(u64::MAX))?;
            assert_eq!(
                all,
                every_id(),
                "every entry once, in order, to the first message"
            );
            assert!(pages.len() >= 4, "pages: {}", pages.len());
            // A chat's first ask by the ids it shows (store ids): the page before the last compaction's kept entries.
            let (before, _) = fx.page_all(OlderAsk::BeforeIds(&["e12", "e13"]))?;
            assert_eq!(before, every_id()[..every_id().len() - 121]);
            by_mode.push(pages);
        }
        assert_eq!(
            by_mode[0], by_mode[1],
            "a streamed page is the indexed page"
        );
        assert_eq!(fx.index_files(), 2);
        Ok(())
    }

    #[test]
    fn a_rotation_between_polls_keeps_the_cursor() -> anyhow::Result<()> {
        let reference = Fixture::new(700, &[])?;
        let (_, want_pages) = reference.page_all(OlderAsk::Cursor(u64::MAX))?;
        assert!(want_pages.len() >= 3);
        for indexed in [true, false] {
            let fx = Fixture::new(700, &[])?;
            let _index = indexed.then(|| fx.indexing());
            let first = fx.page(OlderAsk::Cursor(u64::MAX))?;
            assert_eq!(first.entries, want_pages[0]);
            // The view holds the first page; the agent compacts, the file rotates and grows; then it asks for more.
            fx.rotate(20, "c1")?;
            fx.append(750)?;
            let mut got_pages = vec![first.entries.clone()];
            let mut cursor = first.cursor;
            loop {
                let page = fx.page(OlderAsk::Cursor(cursor))?;
                got_pages.push(page.entries.clone());
                if !page.more {
                    break;
                }
                cursor = page.cursor;
            }
            assert_eq!(
                got_pages, want_pages,
                "no duplicate or dropped entry at the seam"
            );
            // A chat whose first entries (file ids) predate the rotation finds them in the archive.
            let held = want_pages[0][0]["id"]
                .as_str()
                .context("value is missing")?
                .to_owned();
            assert_eq!(
                fx.page(OlderAsk::BeforeIds(&[held.as_str()]))?.entries,
                want_pages[1]
            );
        }
        Ok(())
    }

    #[test]
    fn a_missing_middle_segment_is_skipped() -> anyhow::Result<()> {
        let fx = Fixture::new(100, &[])?;
        fx.rotate(10, "c1")?;
        fx.append(200)?;
        let middle = fx.rotate(10, "c2")?;
        fx.append(300)?;
        fx.rotate(10, "c3")?;
        fx.append(320)?;
        std::fs::remove_file(&middle)?;
        let chain = Chain::open(&fx.active)?;
        assert_eq!(chain.links.len(), 3, "{:?}", chain.links);
        assert!(logged(&middle), "one log line names the missing segment");
        // 0001 (m0..m99), 0003 (copies m190..m199, c2, m200..m299), the active file (copies, c3, m300..m319).
        let mut want = ids(0..100);
        want.extend(ids(190..200));
        want.push("c2".into());
        want.extend(ids(200..300));
        want.push("c3".into());
        want.extend(ids(300..320));
        assert_eq!(chain_ids(&chain, Order::OldestFirst), want);
        assert_eq!(fx.page_all(OlderAsk::Cursor(u64::MAX))?.0, want);
        Ok(())
    }

    #[test]
    fn a_retro_archived_file_is_copies_up_to_its_header() -> anyhow::Result<()> {
        // `0001` holds m0..m199, k1 (keeping m170..), m200..m239; the active file copies m170..m239 with k1, then
        // m240..m299 are new.
        let fx = Fixture::new(200, &[])?;
        fx.compact_in_place("k1", 30)?;
        fx.append(240)?;
        fx.rotate_retro()?;
        fx.append(300)?;
        let mut want = ids(0..200);
        want.push("k1".into());
        want.extend(ids(200..300));
        let chain = Chain::open(&fx.active)?;
        assert_eq!(chain.kept_ids(1).len(), 71, "copies: m170..m239 and k1");
        assert_eq!(chain_ids(&chain, Order::OldestFirst), want);
        let (paged, _) = fx.page_all(OlderAsk::Cursor(u64::MAX))?;
        assert_once(&paged);
        assert_eq!(paged, want);
        let mut db = TranscriptSearchDb::open_in_memory()?;
        index(&mut db, &fx)?;
        assert_eq!(prompts(&db)?, 75, "every prompt (m0, m4, …, m296) once");
        Ok(())
    }

    fn index(db: &mut TranscriptSearchDb, fx: &Fixture) -> anyhow::Result<usize> {
        Ok(db
            .scan_dirs(std::slice::from_ref(&fx.sessions), "mac", None)?
            .entries_added)
    }

    fn found(db: &TranscriptSearchDb, query: &str) -> anyhow::Result<Vec<String>> {
        let request = TranscriptSearchRequest {
            query: query.to_owned(),
            limit: 10,
            ..Default::default()
        };
        let response = db.search(&request, None)?;
        Ok(response.hits.into_iter().map(|h| h.session_id).collect())
    }

    #[test]
    fn search_and_history_index_cover_every_archive() -> anyhow::Result<()> {
        let fx = twice_rotated(&[
            (0, "the zebra quokka migration"),
            (400, "a walrus pelican handoff"),
        ])?;
        let text = std::fs::read_to_string(&fx.active)?;
        assert!(!text.contains("zebra") && !text.contains("walrus"));
        let mut db = TranscriptSearchDb::open_in_memory()?;
        index(&mut db, &fx)?;
        for needle in ["zebra quokka", "walrus pelican", "quokka", "pelican"] {
            assert_eq!(found(&db, needle)?, [SID], "{needle}");
        }
        let started: i64 =
            db.conn()
                .query_row("SELECT started FROM sessions WHERE id = ?1", [SID], |r| {
                    r.get(0)
                })?;
        assert_eq!(
            started,
            parse_iso_ms("2026-10-16T05:32:35.727Z").context("timestamp")?
        );
        assert_eq!(index(&mut db, &fx)?, 0, "each archive is read once");
        Ok(())
    }

    /// Indexed entries that are prompts (`m<n>` with `n % 4 == 0`).
    fn prompts(db: &TranscriptSearchDb) -> anyhow::Result<i64> {
        Ok(db.conn().query_row(
            "SELECT count(*) FROM entries
                 WHERE entry_id GLOB 'm[0-9]*' AND CAST(substr(entry_id, 2) AS INTEGER) % 4 = 0",
            [],
            |r| r.get(0),
        )?)
    }

    #[test]
    fn activity_counts_archived_segments_once_and_reads_them_once() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let mut db = TranscriptSearchDb::open_in_memory()?;
        index(&mut db, &fx)?;
        assert_eq!(
            prompts(&db)?,
            175,
            "every prompt once, copies not counted again"
        );
        assert_eq!(index(&mut db, &fx)?, 0);
        // It grows, then rotates again while known: only what is new is added.
        fx.append(710)?;
        index(&mut db, &fx)?;
        assert_eq!(prompts(&db)?, 178);
        fx.rotate(4, "c3")?;
        index(&mut db, &fx)?;
        assert_eq!(prompts(&db)?, 178);
        Ok(())
    }

    #[test]
    fn a_forked_sibling_shares_the_archives_and_their_indexes() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let _index = fx.indexing();
        // The runtime's `continue_in_sibling`: the file under a new id beside it, its header naming its own segments folder,
        // the archives hardlinked there (their own headers still name the original's).
        let folder = fx.active.parent().context("value is missing")?;
        let sibling = folder.join(format!("{STEM2}.jsonl"));
        let text = std::fs::read_to_string(&fx.active)?
            .replace(&format!("\"id\":\"{SID}\""), &format!("\"id\":\"{SID2}\""))
            .replace(&format!("{STEM}/segments/"), &format!("{STEM2}/segments/"));
        std::fs::write(&sibling, text)?;
        let segments = sibling.with_extension("").join("segments");
        std::fs::create_dir_all(&segments)?;
        for n in ["0001.jsonl.zst", "0002.jsonl.zst"] {
            std::fs::hard_link(
                fx.active.with_extension("").join("segments").join(n),
                segments.join(n),
            )?;
        }
        let (original, _) = fx.page_all(OlderAsk::Cursor(u64::MAX))?;
        let forked = read_older_entries(&sibling, OlderAsk::Cursor(u64::MAX))?
            .context("value is missing")?;
        let mut ids: Vec<String> = Vec::new();
        let mut page = forked;
        loop {
            let mut these: Vec<String> = page
                .entries
                .iter()
                .filter_map(|e| e["id"].as_str().map(str::to_owned))
                .collect();
            these.append(&mut ids);
            ids = these;
            if !page.more {
                break;
            }
            page = read_older_entries(&sibling, OlderAsk::Cursor(page.cursor))?
                .context("value is missing")?;
        }
        assert_eq!(ids, original);
        assert_eq!(
            fx.index_files(),
            2,
            "the hardlinked archives share one index each"
        );
        Ok(())
    }

    #[test]
    fn a_trimmed_index_is_built_again() -> anyhow::Result<()> {
        let a = Fixture::new(400, &[])?;
        a.rotate(20, "c1")?;
        a.append(450)?;
        let b = Fixture::new(400, &[])?;
        b.rotate(20, "c1")?;
        b.append(450)?;
        let dir = a.index_dir();
        let (want_a, _) = {
            let _index = use_index(dir.clone(), u64::MAX, Some(plenty));
            a.page_all(OlderAsk::Cursor(u64::MAX))?
        };
        let one = a.index_bytes();
        // Room for one index: building `b`'s trims `a`'s, which is still cached in memory.
        let _index = use_index(dir.clone(), one + one / 2, Some(plenty));
        assert_eq!(b.page_all(OlderAsk::Cursor(u64::MAX))?.0.len(), 450 + 1);
        assert_eq!(a.index_files(), 1);
        assert_eq!(a.page_all(OlderAsk::Cursor(u64::MAX))?.0, want_a);
        // Its sidecar deleted under it (by hand): the same.
        for e in std::fs::read_dir(&dir)?.flatten() {
            std::fs::remove_file(e.path())?;
        }
        assert_eq!(a.page_all(OlderAsk::Cursor(u64::MAX))?.0, want_a);
        Ok(())
    }

    #[test]
    fn no_index_without_room_or_for_background_readers() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let (want, want_pages) = fx.page_all(OlderAsk::Cursor(u64::MAX))?;
        {
            // Too little free disk, or an index larger than the cap: the page is streamed, nothing is written.
            let _index = use_index(fx.index_dir(), u64::MAX, Some(nothing_free));
            assert_eq!(
                fx.page_all(OlderAsk::Cursor(u64::MAX))?,
                (want.clone(), want_pages.clone())
            );
            let _index = use_index(fx.index_dir(), 1, Some(plenty));
            assert_eq!(
                fx.page_all(OlderAsk::Cursor(u64::MAX))?,
                (want.clone(), want_pages.clone())
            );
        }
        assert_eq!(fx.index_files(), 0);
        // Room to build, but background readers (briefs, indexers, search) stream.
        let _index = fx.indexing();
        let chain = Chain::open(&fx.active)?;
        let tail = chain.archived_tail(64 * 1024);
        assert!(!tail.is_empty() && tail.len() <= 64 * 1024);
        let tail_ids: Vec<&str> = tail.split(|&b| b == b'\n').filter_map(entry_id).collect();
        assert_eq!(
            tail_ids.last(),
            Some(&"m579"),
            "the archive's tail without the active file's copies"
        );
        let mut db = TranscriptSearchDb::open_in_memory()?;
        index(&mut db, &fx)?;
        found(&db, "msg 5")?;
        assert_eq!(fx.index_files(), 0);
        Ok(())
    }

    #[test]
    fn one_read_keeps_the_file_it_opened() -> anyhow::Result<()> {
        let fx = Fixture::new(50, &[])?;
        let before = std::fs::read(&fx.active)?;
        let chain = Chain::open(&fx.active)?;
        // The file rotates between opening the chain and reading it.
        fx.rotate(5, "c1")?;
        let mut src = chain
            .source(chain.active(), Access::Existing)?
            .context("value is missing")?;
        assert_eq!(src.read_at(0, before.len() + 100)?, before);
        Ok(())
    }

    #[test]
    fn long_lines_page_and_stream() -> anyhow::Result<()> {
        let long = "z".repeat(5 * 1024 * 1024);
        let fx = Fixture::new(300, &[(250, &long)])?;
        fx.rotate(10, "c1")?;
        fx.append(320)?;
        let mut by_mode = Vec::new();
        for indexed in [true, false] {
            let _index = indexed.then(|| fx.indexing());
            let (all, pages) = fx.page_all(OlderAsk::Cursor(u64::MAX))?;
            assert_once(&all);
            assert_eq!(all.len(), 321);
            by_mode.push(pages);
        }
        assert_eq!(by_mode[0], by_mode[1]);
        let chain = Chain::open(&fx.active)?;
        assert_eq!(chain_ids(&chain, Order::OldestFirst).len(), 321);
        Ok(())
    }

    #[test]
    fn archived_source_reads_any_range() -> anyhow::Result<()> {
        let fx = twice_rotated(&[])?;
        let _index = fx.indexing();
        let chain = Chain::open(&fx.active)?;
        let raw = zstd::stream::decode_all(File::open(&chain.links[1].path)?)?;
        let mut src = chain
            .source(1, Access::MayIndex)?
            .context("value is missing")?;
        assert_eq!(src.size(), raw.len() as u64);
        for (pos, len) in [(0, 10), (5, 70_000), (raw.len() - 3, 50), (1000, raw.len())] {
            let got = src.read_at(pos as u64, len)?;
            assert_eq!(got, raw[pos..(pos + len).min(raw.len())]);
        }
        assert_eq!(
            chain.kept_ids(1),
            ids(280..300).into_iter().chain(["c1".to_owned()]).collect()
        );
        Ok(())
    }

    #[test]
    fn an_unrotated_file_pages_by_plain_offsets() -> anyhow::Result<()> {
        let fx = Fixture::new(700, &[])?;
        let bytes = std::fs::read(&fx.active)?;
        assert!(!Chain::open(&fx.active)?.rotated());
        let mut cursor = u64::MAX;
        loop {
            let page = fx.page(OlderAsk::Cursor(cursor))?;
            if !page.more {
                assert_eq!(page.cursor, 0);
                break;
            }
            let first = format!("{}\n", page.entries[0]);
            let at = usize::try_from(page.cursor)?;
            assert!(
                bytes[at..].starts_with(first.as_bytes()),
                "the cursor is the page's byte offset"
            );
            cursor = page.cursor;
        }
        Ok(())
    }
}
