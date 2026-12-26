//! Input clipping, counted in UTF-16 units so vectors match those the TypeScript indexer wrote.

const ELISION_MARKER: &str = "\n\n[...]\n\n";

/// Keep the head and tail of `text` within `max_utf16` units; 0 means no limit.
pub(crate) fn clip_to_window(text: &str, max_utf16: usize) -> String {
    if max_utf16 == 0 || text.encode_utf16().count() <= max_utf16 {
        return text.to_owned();
    }
    if max_utf16 <= ELISION_MARKER.len() + 16 {
        return utf16_tail(text, max_utf16).to_owned();
    }
    let budget = max_utf16 - ELISION_MARKER.len();
    let head = utf16_head(text, budget / 2);
    let tail = utf16_tail(text, budget - budget / 2);
    format!("{head}{ELISION_MARKER}{tail}")
}

fn utf16_head(text: &str, max_units: usize) -> &str {
    let mut used = 0;
    let end = text.char_indices().find_map(|(idx, ch)| {
        used += ch.len_utf16();
        (used > max_units).then_some(idx)
    });
    &text[..end.unwrap_or(text.len())]
}

fn utf16_tail(text: &str, max_units: usize) -> &str {
    let mut used = 0;
    let start = text.char_indices().rev().find_map(|(idx, ch)| {
        used += ch.len_utf16();
        (used > max_units).then_some(idx + ch.len_utf8())
    });
    &text[start.unwrap_or(0)..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_head_and_tail() {
        assert_eq!(clip_to_window("short", 100), "short");
        let long = format!("{}{}", "a".repeat(100), "z".repeat(100));
        assert_eq!(clip_to_window(&long, 0), long);
        let clipped = clip_to_window(&long, 49);
        assert_eq!(clipped.len(), 49);
        assert!(clipped.starts_with("aaaa") && clipped.ends_with("zzzz"));
        assert!(clipped.contains(ELISION_MARKER));
        assert_eq!(clip_to_window(&long, 10), "z".repeat(10));
    }

    #[test]
    fn never_splits_a_surrogate_pair() {
        let text = "\u{1F600}".repeat(50);
        assert_eq!(clip_to_window(&text, 5), "\u{1F600}".repeat(2));
        assert!(clip_to_window(&text, 50).encode_utf16().count() <= 50);
    }
}
