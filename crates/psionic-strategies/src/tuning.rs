//! Numeric constants for `search.rs` and `voice.rs`.

pub const BM25_K1: f64 = 1.2;
pub const BM25_B: f64 = 0.6;
pub const RRF_K: f64 = 60.0;

/// Neighbour share in a contextual vector.
pub const PREV_WEIGHT: f32 = 0.55;
pub const NEXT_WEIGHT: f32 = 0.30;

/// Relevance mix; each part lies in 0..=1.
pub const W_BM25: f64 = 0.20;
pub const W_BM25_CONTEXT: f64 = 0.15;
pub const W_VECTOR: f64 = 0.30;
pub const W_CONTEXT: f64 = 0.40;
pub const W_CONCEPT: f64 = 0.25;
pub const W_VOICE: f64 = 0.30;
pub const W_STRATEGY: f64 = 0.25;
pub const W_RECENCY: f64 = 0.06;

/// Share of relevance kept by a zero prior.
pub const PRIOR_FLOOR: f64 = 0.25;

/// Directive prior: logistic weights.
pub const D_BIAS: f64 = -1.2;
pub const D_REPLY: f64 = 0.7;
pub const D_CUE: f64 = 0.8;
pub const D_OPENING: f64 = 0.9;
pub const D_TERSE: f64 = 0.6;
pub const D_REPEAT: f64 = 0.8;
pub const D_QUESTION: f64 = -0.8;
pub const D_LONG: f64 = -1.0;
pub const D_SESSION_START: f64 = -0.6;
pub const D_ONE_OFF: f64 = -2.6;
pub const D_LEARNED: f64 = 0.8;
pub const MAX_CUES: usize = 3;
pub const TERSE_WORDS: usize = 30;
pub const LONG_WORDS: usize = 90;
pub const REPEAT_SIM: f32 = 0.55;
pub const REPEAT_CAP: usize = 3;
/// Newest user turns that every turn is compared with to find repeats.
pub const REPEAT_POOL: usize = 256;

pub const MAX_FRAMES: usize = 6;
pub const FRAME_WORDS: usize = 4;
pub const TOPIC_WORDS: usize = 6;

pub const STRATEGY_LIMIT: usize = 6;
/// Strategies whose SQL one search runs, best match first.
pub const STRATEGY_RUNS: usize = 8;
/// First letters shared by all turns a strategy finds, from which it counts as one about how the user opens a
/// correction and not about a topic.
pub const OPENING_CHARS: usize = 2;
pub const PHRASING_MIN_SIM: f32 = 0.45;

/// Same-subject thresholds and the drop applied to a replaced turn.
pub const SUPERSEDE_OWN: f32 = 0.50;
pub const SUPERSEDE_CONTEXT: f32 = 0.62;
pub const SUPERSEDE_PRIOR: f64 = 0.45;
pub const SUPERSEDE_DROP: f64 = 0.60;
pub const POOL: usize = 40;

/// Mode `rlm`. The sample limits keep the phrasing prompt under the sub-model's limit even if every character
/// is escaped; the judge prompt instead sheds its lowest-ranked candidates until it fits.
pub const SAMPLE_DIRECTIVE: usize = 40;
pub const SAMPLE_SPREAD: usize = 30;
pub const SAMPLE_CHARS: usize = 220;
pub const NAME_CHARS: usize = 60;
pub const QUERY_CHARS: usize = 1_500;
pub const HINT_CHARS: usize = 200;
pub const HINT_PHRASINGS: usize = 3;
pub const PHRASED_CHARS: usize = 200;
pub const MAX_PHRASED: usize = 20;
/// Leading hits by which `learn` tells whether a phrasing found the verified evidence.
pub const PHRASED_HITS: usize = 5;
pub const LIST_DEPTH: usize = 100;
pub const JUDGE_POOL: usize = 64;
pub const CANDIDATE_CHARS: usize = 420;
pub const NEAR_CHARS: usize = 160;
