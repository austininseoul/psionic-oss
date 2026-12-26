//! Seals, verifies and gates psionic benchmark reports, and scans submissions for hardcoded answers.
//!
//! The seal is tamper-evident, not tamper-proof: whoever can rewrite the repository can also
//! reseal it, so the pushed git history is the anchor.

pub mod report;
pub mod scan;
pub mod seal;
pub mod verify;

use sha2::{Digest, Sha256};

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
