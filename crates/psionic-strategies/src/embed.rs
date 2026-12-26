use std::collections::HashMap;

use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use crate::types::{Error, Result};

static ASSET: &[u8] = include_bytes!("../assets/potion-base-8m.pse1");
const MAX_WORD_CHARS: usize = 100;

pub trait Embedder {
    fn dim(&self) -> usize;
    /// L2-normalised vector; all zeros when no token is known.
    fn embed(&self, text: &str) -> Vec<f32>;

    fn embed_i8(&self, text: &str) -> Vec<i8> {
        quantise(&self.embed(text))
    }
}

pub fn quantise(v: &[f32]) -> Vec<i8> {
    v.iter()
        .map(|x| (x * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

/// Cosine of two quantised unit vectors.
pub fn dot(a: &[i8], b: &[i8]) -> f32 {
    let sum: i32 = a
        .iter()
        .zip(b)
        .map(|(x, y)| i32::from(*x) * i32::from(*y))
        .sum();
    sum as f32 / (127.0 * 127.0)
}

pub struct StaticEmbedder {
    vocab: HashMap<&'static str, u32>,
    /// Longest vocabulary entry in bytes; no longer piece can match.
    max_piece: usize,
    unk: Option<u32>,
    dim: usize,
    scale: Vec<f32>,
    rows: &'static [u8],
}

fn take(bytes: &mut &'static [u8], n: usize) -> Result<&'static [u8]> {
    let (head, tail) = bytes.split_at_checked(n).ok_or(Error::Asset("truncated"))?;
    *bytes = tail;
    Ok(head)
}

fn take_u32(bytes: &mut &'static [u8]) -> Result<usize> {
    let raw = take(bytes, 4)?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize)
}

impl StaticEmbedder {
    pub fn new() -> Result<Self> {
        let mut rest = ASSET;
        if take(&mut rest, 4)? != b"PSE1" {
            return Err(Error::Asset("bad magic"));
        }
        let size = take_u32(&mut rest)?;
        let dim = take_u32(&mut rest)?;
        let token_bytes = take_u32(&mut rest)?;
        let tokens = std::str::from_utf8(take(&mut rest, token_bytes)?)
            .map_err(|_| Error::Asset("tokens are not utf-8"))?;
        let mut vocab = HashMap::with_capacity(size);
        let mut count = 0;
        let mut max_piece = 0;
        for (id, token) in tokens.split('\n').enumerate() {
            vocab.insert(token, id as u32);
            count += 1;
            max_piece = max_piece.max(token.len());
        }
        if count != size {
            return Err(Error::Asset("token count mismatch"));
        }
        let scale = take(&mut rest, size * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let rows = take(&mut rest, size * dim)?;
        if !rest.is_empty() {
            return Err(Error::Asset("trailing bytes"));
        }
        let unk = vocab.get("[UNK]").copied();
        Ok(Self {
            vocab,
            max_piece,
            unk,
            dim,
            scale,
            rows,
        })
    }

    pub fn token_ids(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut token = String::new();
        let mut word = String::new();
        for c in text.chars() {
            if is_removed(c) {
                continue;
            }
            if c.is_whitespace() {
                self.finish_token(&mut token, &mut word, &mut ids);
            } else if is_cjk(c) {
                self.finish_token(&mut token, &mut word, &mut ids);
                token.push(c);
                self.finish_token(&mut token, &mut word, &mut ids);
            } else {
                token.push(c);
            }
        }
        self.finish_token(&mut token, &mut word, &mut ids);
        ids
    }

    /// Lowercases, strips accents and splits punctuation of one whitespace-delimited token, then clears it.
    /// Lowercasing sees the whole token because a final sigma depends on its neighbours.
    fn finish_token(&self, token: &mut String, word: &mut String, ids: &mut Vec<u32>) {
        if token.is_empty() {
            return;
        }
        if token.is_ascii() {
            token.make_ascii_lowercase();
            self.split_punctuation(token.chars(), word, ids);
        } else {
            let lower = token.to_lowercase();
            let stripped = lower.nfd().filter(|c| {
                c.is_ascii() || get_general_category(*c) != GeneralCategory::NonspacingMark
            });
            self.split_punctuation(stripped, word, ids);
        }
        token.clear();
    }

    fn split_punctuation(
        &self,
        chars: impl Iterator<Item = char>,
        word: &mut String,
        ids: &mut Vec<u32>,
    ) {
        for c in chars {
            if is_punctuation(c) {
                self.wordpiece(word, ids);
                word.clear();
                self.wordpiece(c.encode_utf8(&mut [0; 4]), ids);
            } else {
                word.push(c);
            }
        }
        self.wordpiece(word, ids);
        word.clear();
    }

    fn wordpiece(&self, word: &str, ids: &mut Vec<u32>) {
        if word.chars().count() > MAX_WORD_CHARS {
            return;
        }
        let first = ids.len();
        let mut start = 0;
        let mut piece = String::with_capacity(word.len() + 2);
        while start < word.len() {
            let mut end = word.len().min(start + self.max_piece);
            let hit = loop {
                if end <= start {
                    break None;
                }
                if word.is_char_boundary(end) {
                    piece.clear();
                    if start > 0 {
                        piece.push_str("##");
                    }
                    piece.push_str(&word[start..end]);
                    if let Some(id) = self.vocab.get(piece.as_str()) {
                        break Some(*id);
                    }
                }
                end -= 1;
            };
            match hit {
                Some(id) => {
                    ids.push(id);
                    start = end;
                }
                // One unknown piece makes the whole word [UNK], which is dropped.
                None => {
                    ids.truncate(first);
                    return;
                }
            }
        }
    }
}

impl Embedder for StaticEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0f32; self.dim];
        for id in self.token_ids(text) {
            if Some(id) == self.unk {
                continue;
            }
            let id = id as usize;
            let row = &self.rows[id * self.dim..(id + 1) * self.dim];
            for (o, b) in out.iter_mut().zip(row) {
                *o += f32::from(*b as i8) * self.scale[id];
            }
        }
        // Normalising removes the 1/n of the mean.
        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            out.iter_mut().for_each(|x| *x /= norm);
        }
        out
    }
}

/// Control and format characters, NUL and U+FFFD; tab, newline and carriage return are whitespace.
fn is_removed(c: char) -> bool {
    match c {
        '\t' | '\n' | '\r' => false,
        '\u{fffd}' => true,
        _ if c.is_ascii() => c.is_ascii_control(),
        _ => matches!(
            get_general_category(c),
            GeneralCategory::Control | GeneralCategory::Format
        ),
    }
}

fn is_punctuation(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    matches!(
        get_general_category(c),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
    )
}

fn is_cjk(c: char) -> bool {
    matches!(u32::from(c), 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF
        | 0x2A700..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}
