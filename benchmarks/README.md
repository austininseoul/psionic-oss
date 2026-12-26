# Psionic Public Benchmark Subset

Derived public benchmark verdicts exported from Psionic's SHA-256 sealed ledger (`integrity_errors: []`, `omitted_internal_suites_count: 6`; see `manifest.json` for both source and exported hashes).

| Suite | Split | Score | Target | System Under Test | Judge | Dataset SHA-256 | Verdict |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `enterpriserag_bench` | 500/500 | **95.09%** | > 98.36% | python_harness | anthropic/claude-sonnet-5-6 (req: openai/gpt-5.4) | `f9524b9157cd...` | **NOT_COMPARABLE** |
| `longmemeval_s` | 500/500 | **99.2%** | >= 98.2% | python_harness | anthropic/claude-sonnet-5-6 (req: anthropic/claude-sonnet-5-6) | `d6f21ea9d60a...` | **MET** |
| `locomo_mem0` | 1540/1540 | **97.47%** | >= 96.1% | python_harness | anthropic/claude-opus-5-6 (req: openai/gpt-4o) | `79fa87e90f04...` | **NOT_COMPARABLE** |
| `locomo_strict` | —/1540 | _unscored_ | >= 94.94% | pending | Deterministic (req: openai/gpt-4o) | `unsealed` | **NO_EVIDENCE** |
| `supportbench` | 114/114 | **99.12%** | >= 95.61% | python_harness | anthropic/claude-opus-5-6 (req: google/gemma-4-26b-a4b-it) | `286a48b8f506...` | **NOT_COMPARABLE** |
| `atm_bench` | 1013/1013 | **97.75%** | >= 95.58% | python_harness | Deterministic (req: Deterministic) | `ab6eaa9df62f...` | **MET** |
| `legalbench_mini_no_filenames` | 776/776 | **98.66%** | >= 89.89% | python_harness | Deterministic (req: Deterministic) | `unsealed` | **INCOMPLETE** |
| `legalbench_mini_with_filenames` | 776/776 | **98.66%** | >= 95.21% | python_harness | Deterministic (req: Deterministic) | `unsealed` | **INCOMPLETE** |
| `vidore_v3_markdown` | 2419/2419 | **70.79%** | >= 69.95% | python_harness | Deterministic (req: Deterministic) | `unsealed` | **INCOMPLETE** |
| `vidore_v3_pdf` | 2419/2419 | **70.85%** | >= 69.81% | python_harness | Deterministic (req: Deterministic) | `unsealed` | **INCOMPLETE** |

Notes:
- `MET` requires exact split count, pinned `dataset_sha256`, and matching `required_judge`.
- `INCOMPLETE` indicates missing dataset SHA-256 seal or pending clean post-fix rerun.
- `NOT_COMPARABLE` indicates a Claude judge was used rather than the original paper's judge.
