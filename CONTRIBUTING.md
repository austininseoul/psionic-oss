# Contributing to Psionic

Thank you for contributing to Psionic.

## Local Development

```bash
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
node --test "packages/psionic-sdk/test/*.test.mjs" "packages/psionic-mcp/test/*.test.mjs"
```

## Standards

- Keep `unsafe_code = "forbid"`, `clippy::unwrap_used = "deny"`, and `clippy::expect_used = "deny"` clean.
- Add regression tests for every bug fix or protocol change.
