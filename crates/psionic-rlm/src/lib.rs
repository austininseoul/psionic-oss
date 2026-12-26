//! Stateful in-process JavaScript RLM engine over a read-only SQLite memory spine.
#![forbid(unsafe_code)]

pub mod agent;
pub mod assets;
pub mod engine;
pub mod infer;
pub mod mcp;
pub mod scopewall;
pub mod scrub;
pub mod search;
pub mod store;
pub mod types;

pub use types::*;
