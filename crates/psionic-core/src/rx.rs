//! Constant regex construction.

use regex::Regex;

/// Compile a constant pattern.
///
/// A bad pattern is a programming error in a safety-relevant matcher, so it stops the process instead of
/// degrading to "never matches".
pub fn re(pattern: &str) -> Regex {
    match Regex::new(pattern) {
        Ok(regex) => regex,
        Err(error) => panic!("invalid constant regex {pattern:?}: {error}"),
    }
}
