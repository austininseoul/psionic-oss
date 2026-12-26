//! The sub-model a search may consult in mode `rlm`, and the limits put on it.

use std::cell::Cell;

use serde_json::Value;

pub const MAX_ASKS: usize = 3;
pub const MAX_PROMPT_CHARS: usize = 60_000;
pub const MAX_ANSWER_TOKENS: u32 = 1_500;
/// Far above what `MAX_ANSWER_TOKENS` can yield; longer answers are hostile.
const MAX_ANSWER_BYTES: usize = 64_000;

pub trait SubModel {
    /// `None` means no usable answer; callers must cope without one.
    fn ask(&self, prompt: &str, max_tokens: u32) -> Option<String>;
}

pub struct NoModel;

impl SubModel for NoModel {
    fn ask(&self, _: &str, _: u32) -> Option<String> {
        None
    }
}

/// Enforces the limits of one search, whatever the caller requests.
pub struct Budget<'a> {
    inner: &'a dyn SubModel,
    left: Cell<usize>,
}

impl<'a> Budget<'a> {
    pub fn new(inner: &'a dyn SubModel) -> Self {
        Self {
            inner,
            left: Cell::new(MAX_ASKS),
        }
    }
}

impl SubModel for Budget<'_> {
    fn ask(&self, prompt: &str, max_tokens: u32) -> Option<String> {
        if self.left.get() == 0 || prompt.chars().count() > MAX_PROMPT_CHARS {
            return None;
        }
        self.left.set(self.left.get() - 1);
        self.inner
            .ask(prompt, max_tokens.clamp(1, MAX_ANSWER_TOKENS))
            .filter(|a| a.len() <= MAX_ANSWER_BYTES)
    }
}

/// The array under `key` in the last JSON object of `answer` that has one; prose around it is ignored.
pub fn answer_list(answer: &str, key: &str) -> Option<Vec<Value>> {
    answer.rmatch_indices('{').find_map(|(at, _)| {
        let first = serde_json::Deserializer::from_str(&answer[at..])
            .into_iter::<Value>()
            .next();
        match first?.ok()?.get_mut(key)?.take() {
            Value::Array(items) => Some(items),
            _ => None,
        }
    })
}
