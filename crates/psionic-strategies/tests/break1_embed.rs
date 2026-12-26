#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Tokeniser equality with BERT uncased, on golden ids from an independent Python implementation
//! (stdlib `unicodedata`: clean, space CJK, split, lowercase, NFD minus Mn, split punctuation, wordpiece).

use std::time::{Duration, Instant};

use psionic_strategies::embed::{Embedder, StaticEmbedder};
use psionic_strategies::types::Result;

const GOLDEN: &[(&str, &[u32])] = &[
    (
        "한국어 테스트",
        &[
            475, 29012, 29027, 28997, 29020, 29026, 29005, 29014, 473, 29015, 29003, 29023, 29009,
            29023,
        ],
    ),
    ("Ελλάδα ά", &[165, 28733, 28733, 13614, 28728, 13614, 161]),
    ("ΟΔΟΣ.", &[175, 28728, 14303, 18]),
    (
        "ह\u{93f}न\u{94d}द\u{940} म\u{947}\u{902}।",
        &[345, 28883, 28869, 28867, 28884, 337, 350],
    ),
    ("ザ ガ ば", &[711, 706, 678]),
    ("ế ồ", &[47, 57]),
    ("ǖ ǟ ȧ ḿ ẁ", &[63, 43, 43, 55, 65]),
    ("soft\u{ad}hyphen", &[2736, 9542, 7464, 1374]),
    (
        "word\u{2060}joiner bidi\u{202a}text\u{202c}",
        &[1779, 4564, 25461, 6232, 3227, 17419],
    ),
    ("a\u{85}b", &[10119]),
    ("Việt Nam tiếng", &[18716, 14131, 4501, 2076]),
    ("عربي، نص؟", &[294, 16155, 28822, 13504, 274, 302, 28832]),
    (
        "Привет мой йод ёлка",
        &[
            200, 15862, 9331, 24535, 14296, 21925, 197, 13156, 9331, 194, 13156, 28748, 191, 28442,
            27604,
        ],
    ),
    (
        "ש\u{5b8}\u{5c1}לו\u{5b9}ם־עולם",
        &[272, 28805, 28798, 28806, 246, 265, 28798, 28805, 28806],
    ),
    ("ภาษาไทย", &[]),
    ("漢字kanji漢", &[910, 21833, 3484, 910]),
    ("a\u{2028}b\u{3000}c\td", &[43, 44, 45, 46]),
    ("$5+3<9 “x”…", &[8, 25, 15, 23, 32, 29, 529, 66, 530, 535]),
    ("İstanbul STRASSE ß", &[8966, 1364, 7186, 2372, 102]),
    ("\0�\u{200b}", &[]),
];

#[test]
fn token_ids_equal_bert_uncased() -> Result<()> {
    let embedder = StaticEmbedder::new()?;
    for (text, ids) in GOLDEN {
        assert_eq!(embedder.token_ids(text), *ids, "{text:?}");
    }
    Ok(())
}

#[test]
fn word_cap_counts_chars_after_accents_are_stripped() -> Result<()> {
    let embedder = StaticEmbedder::new()?;
    let plain = embedder.token_ids(&"a".repeat(100));
    assert!(!plain.is_empty());
    assert_eq!(embedder.token_ids(&"a\u{301}".repeat(100)), plain);
    assert!(embedder.token_ids(&"a".repeat(101)).is_empty());
    assert!(embedder.token_ids(&"a\u{301}".repeat(101)).is_empty());
    Ok(())
}

/// Release takes under 0.5 s per text; the limit only catches superlinear work.
#[test]
fn one_megabyte_embeds_in_bounded_time() -> Result<()> {
    let embedder = StaticEmbedder::new()?;
    let longest_words = format!("{} ", "q".repeat(100));
    for unit in [
        "a",
        "\u{327}\u{301}",
        "Σ'''''",
        "漢",
        "Привет мой ",
        &longest_words,
    ] {
        let text = unit.repeat((1 << 20) / unit.len());
        let start = Instant::now();
        embedder.embed(&text);
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "{unit:?}: {:?}",
            start.elapsed()
        );
    }
    Ok(())
}
