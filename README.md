# taut-ai

Formally verified AI operators, multi-backend autograd, kernel auto-tuning, and distributed collective training for Taut.

[![Taut Package CI](https://github.com/taut-lang/taut-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/taut-lang/taut-ai/actions/workflows/ci.yml)

> **Source of truth**: Exported and SHA-256 lockfile-verified from [`taut-lang/taut`](https://github.com/taut-lang/taut) (`packages/taut-ai/`) via `taut pkg export-repo`.

## Highlights

- Verified `Linear`, `RMSNorm`, `GELU`, `Softmax+CrossEntropy`, and `AdamW` forward/backward passes (`autograd.taut`, `kernels.taut`)
- Hardware shared-memory & register-budget kernel auto-tuner (`autotune.taut`)
- Formally verified multi-rank Ring-AllReduce, AllGather, Broadcast, and DP-AdamW (`distributed.taut`)
- Portable zero-Rust NCCL C-ABI shim (`nccl_shim.c`) with deterministic Perceus RC (`live=0`)

## Usage

Add `taut_ai` to your project's `taut.toml`:

```toml
[dependencies.taut_ai]
git = "https://github.com/taut-lang/taut-ai.git"
```

Then sync and verify lockfile integrity:

```bash
taut pkg sync
taut pkg verify .
```

## Verify & Test Locally

Install Taut (macOS / Linux via Homebrew):

```bash
brew install taut-lang/tap/taut
```

Run package integrity verification and formal tests:

```bash
taut pkg verify .
taut test .
```

## License

MIT — see [LICENSE](LICENSE).
