# TASTE Pack 3 — Temporal Graph Variant: Supersession + Validity-Window Taste Engine (FastAPI + MCP + CLI)

Pack 3 of the public TASTE cohort: the **temporal graph** permutation of the taste engine, modelling
standards as a typed graph of decisions, rules, and exemplars with supersession edges and validity
windows — so taste can age explicitly ("we used to do X, now Y") instead of being silently replaced.

[![repo](https://img.shields.io/badge/repo-DGFcorporations%2Ftaste--3--public-blue)](https://github.com/DGFcorporations/taste-3-public)
[![version](https://img.shields.io/badge/version-0.1.0-informational)](pyproject.toml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

## Video walkthrough

**Not recorded yet.** Replace `https://youtu.be/REPLACE_WITH_VIDEO_ID` below once footage exists.

> https://youtu.be/REPLACE_WITH_VIDEO_ID

What to film: `taste approve <standard_id> --rationale "..."` after the exact interactive review, then
`taste supersede`, then `taste history` and `taste drift --as-of <date>` — to show a rule aging through
its validity window while the old node is retained rather than deleted.

## What this pack is

This is a **Python engine repository**, not a prompt pack or a skills folder. It ships the mechanics:
source modules, an ASGI API, an MCP stdio server, an operator CLI, and the largest of the cohort's
three test suites.

| Field | Value | Evidence in this repo |
|---|---|---|
| Pack number | 3 of 3 (the temporal-graph permutation) | `VARIANT.md` — "VARIANT: taste-3 — temporal graph" |
| Category | Reference implementation — temporal AI standards engine | `taste/temporal.py`, `taste/core.py`, `taste/inject.py` |
| Axes under test | A3 (temporal knowledge graph), with B4 · D4 · I3 diverging; C1 · E1 · F1 · G1 · J1 held at the control | `VARIANT.md` |
| Interfaces | HTTP (FastAPI over a private Unix socket), MCP stdio, `taste` CLI | `taste/api.py`, `taste/mcp_server.py`, `taste/cli.py` |
| Storage | SQLite WAL with a node table and an edge table | `taste/store.py`, `VARIANT.md` |
| Retrieval | Seed-inclusive one-hop graph traversal over one immutable corpus revision | `taste/core.py` |
| Embeddings | all-MiniLM-L6-v2, lazy CPU ONNX inference, repository-local model cache | `taste/embed.py`, `taste/config.py` |
| Profile isolation | Standards graphs are addressed per profile (default `owner`) | `taste/cli.py`, `taste/store.py` |
| Package version | `0.1.0` | `pyproject.toml` |
| Maturity | Most hardened of the three: exact-pinned dependencies, `strict = true` mypy config, and `integration` / `performance` test markers | `pyproject.toml` |

**The cohort:** [taste-1-public](https://github.com/DGFcorporations/taste-1-public) is the control,
[taste-2-public](https://github.com/DGFcorporations/taste-2-public) is the semantic-heavy permutation.
Each repo is an independent implementation; the shared contract is what makes them comparable.

## Component inventory

Every path below is tracked in this repository. Purposes are taken from each file's own docstring.

### Engine modules (`taste/`)

| Module | Path | Purpose (from the file itself) |
|---|---|---|
| Package root | `taste/__init__.py` | Package marker only — the modules are imported directly, with no aggregate re-export |
| Contract API | `taste/api.py` | HTTP v1 adapter with bounded bodies and sanitized failures; exposes `/meta`, `/check`, `GET /standards`, `POST /standards/{id}/confirm` plus the eight operation routes |
| Operator CLI | `taste/cli.py` | Operator commands where activation requires an exact interactive review: `serve`, `mcp`, `export`, `import`, `reviews`, `approve`, `supersede`, `history`, `drift` |
| Runtime settings | `taste/config.py` | Trusted settings with confined writable paths inside the repository, plus the tuning constants (`SEED_COUNT`, `RETRIEVAL_LIMIT`, `HONE_LIMIT`, `DRIFT_DAYS`, …) |
| Retrieval core | `taste/core.py` | Seed-inclusive one-hop retrieval over one immutable corpus revision |
| Embedding | `taste/embed.py` | Lazy CPU MiniLM inference with repository-local downloads and bounded vectors |
| Errors | `taste/errors.py` | Stable domain failures shared by HTTP, MCP, and local policy |
| Feedback | `taste/feedback.py` | One atomic persistence call recording rationale and real content evidence |
| Hone | `taste/hone.py` | Best-of-three selection with irreversible, task-wide SQLite reservations |
| Ingest | `taste/ingest.py` | Conservative, text-only extraction that creates proposals and never approval |
| Inject | `taste/inject.py` | Compiles one coherent taste snapshot into a stable v1 packet |
| Interview | `taste/interview.py` | Deterministic questions for explicitly unresolved task dimensions |
| MCP server | `taste/mcp_server.py` | Exactly four MCP tools carrying the HTTP service's business payloads |
| Mirror | `taste/mirror.py` | Intent echo and elimination evidence, with durable unattended review |
| Wire models | `taste/models.py` | Independent TASTE v1 wire models and temporal graph atoms |
| Providers | `taste/providers.py` | Explicit cloud adapters and the disclosed, deterministic P3 baseline generator |
| Score | `taste/score.py` | Auditable rules gate with cost-shaped, validated borderline judging |
| Segments | `taste/segments.py` | Fixed J1 segmentation and shared, deterministic task identity |
| Service | `taste/service.py` | Shared use cases, validation, dependency ownership, and safe diagnostics |
| Store | `taste/store.py` | SQLite persistence owning all durable taste transitions and their invariants |
| Temporal | `taste/temporal.py` | UTC validity policy and read-only temporal views over coherent snapshots — approval, drift, and history |

### Test suite (`tests/`)

| File | Path | Covers |
|---|---|---|
| Package marker | `tests/__init__.py` | Makes `tests/` an importable package |
| Fixture setup | `tests/conftest.py` | Repository-local, synthetic test isolation with no application imports |
| HTTP | `tests/test_api.py` | HTTP/domain boundaries using synthetic private stores and no live provider |
| CLI | `tests/test_cli.py` | Operator command behaviour |
| Config | `tests/test_config.py` | Path and secret boundaries on synthetic repository-local fixtures |
| Feedback | `tests/test_feedback.py` | Conservative extraction and feedback atomicity on synthetic stores |
| Hone | `tests/test_hone.py` | Task-wide reservations are protected; violating winners are rejected |
| Imports | `tests/test_imports.py` | Portable synthetic records keep declarations without importing authority |
| Interview | `tests/test_interview.py` | Synthetic task coverage; approved taste must actually resolve a dimension |
| MCP | `tests/test_mcp.py` | Actual stdio MCP initialization, tool calls, and HTTP payload parity |
| MiniLM | `tests/test_minilm.py` | Real C1 acceptance: actual CPU ONNX MiniLM over synthetic text only |
| Mirror | `tests/test_mirror.py` | Mirror gates describing intent and durable review state using synthetic data |
| Models | `tests/test_models.py` | Boundary tests — malformed data must never enter graph policy |
| Packets | `tests/test_packets.py` | Stable, bounded packets following approved links and real frozen content |
| Performance | `tests/test_performance.py` | Policy-scale measurements on a disclosed synthetic embedder, not C1 throughput |
| Retrieval | `tests/test_retrieval.py` | B4 policy tests on disclosed synthetic vectors, never a semantic model |
| Runtime | `tests/test_runtime.py` | Real Granian private Unix socket startup/request/shutdown against a synthetic DB |
| Scoring | `tests/test_score.py` | Catches hard-rule bypasses, false judging, and corrupt provider output |
| Store | `tests/test_store.py` | Synthetic persistence boundary tests; no owner corpus is accessed |
| Temporal | `tests/test_temporal.py` | Validity windows, supersession history, and drift reporting |

### Repository files

| File | Path | Purpose |
|---|---|---|
| README | `README.md` | This document |
| Variant record | `VARIANT.md` | The thesis under test, the A–J permutation table, the owner amendment, and the "Implemented boundaries" disclosure |
| Project metadata | `pyproject.toml` | Package `taste-3` v0.1.0 with exact-pinned dependencies, the `taste` console script, `integration`/`performance` markers, and strict mypy settings |
| Placement law | `AGENTS.md` | Root-scoped file placement law for agents working in this repo |
| Ignore rules | `.gitignore` | Keeps secrets, databases, the corpus, virtualenvs, and scratch out of Git |

## How to use it

<details>
<summary><b>Install and run the engine</b></summary>

```bash
pip install -e .           # exact-pinned runtime dependencies
pip install -e ".[dev]"    # plus pytest, ruff, mypy
```

```bash
taste serve                          # Granian ASGI over a private Unix socket
                                     # default: <repo>/data/taste-3.sock
taste serve --socket <path>
taste mcp                            # MCP stdio server
taste --help
```

Temporal graph operator commands (each takes `--profile`, default `owner`):

```bash
taste export --state active --output snapshot.json
taste import <file>
taste reviews
taste approve <standard_id> --rationale "..."
taste supersede <standard_id> --rationale "..." <old_id> ...
taste history [standard_id]
taste drift --as-of <ISO-8601 timestamp>
```

Environment variables read by the code: `TASTE3_DB`, `TASTE3_MODEL_CACHE`, `TASTE3_API_BASE`,
`TASTE3_API_KEY`, `TASTE3_API_MODEL`, `TASTE3_API_TIMEOUT`. All configured writes are confined to
paths inside the repository, and a configured API base must be HTTPS.

</details>

<details>
<summary><b>(a) Clone the whole repository</b></summary>

```bash
git clone https://github.com/DGFcorporations/taste-3-public.git
```

</details>

<details>
<summary><b>(b) Clone with the GitHub CLI</b></summary>

```bash
gh repo clone DGFcorporations/taste-3-public
```

</details>

<details>
<summary><b>(c) Download as a ZIP</b></summary>

On <https://github.com/DGFcorporations/taste-3-public>, click the green **Code** button →
**Download ZIP**. No git required.

</details>

<details>
<summary><b>(d) Sparse-checkout just the engine source</b></summary>

Grabs only the `taste/` package without the test suite:

```bash
git clone --no-checkout --filter=blob:none https://github.com/DGFcorporations/taste-3-public.git
cd taste-3-public
git sparse-checkout init --cone
git sparse-checkout set taste
git checkout main
```

Any tracked top-level directory works as the target — `taste` or `tests`.

</details>

<details>
<summary><b>(e) Download one file raw</b></summary>

```bash
curl -LO https://raw.githubusercontent.com/DGFcorporations/taste-3-public/main/VARIANT.md
```

Substitute any tracked path for `VARIANT.md` — for example
`https://raw.githubusercontent.com/DGFcorporations/taste-3-public/main/taste/temporal.py`.

</details>

<details>
<summary><b>Wire the MCP server into an agent</b></summary>

The MCP surface is deliberately narrow: exactly four tools — `taste_packet`, `taste_score`,
`taste_feedback`, `taste_recall` — whose payloads are the same as the HTTP service's.

```bash
taste mcp           # or: python -m taste.mcp_server
```

Register it as a stdio MCP server in your agent's own MCP server configuration file (consult that
product's docs for the location and schema). This repository does not prescribe or ship an agent
config path — it only provides the server command above.

</details>

## Frequently asked questions

<details>
<summary><b>Is this a skills / prompt pack I can drop into an agent?</b></summary>

No. It is a Python package that runs as a service over HTTP or MCP. What an agent consumes is the
compiled v1 *packet* from `taste_packet` / `POST /packet`, built from one coherent, immutable taste
snapshot rather than from live re-ranking.

</details>

<details>
<summary><b>What does "temporal" actually change about a standard?</b></summary>

Standards carry a validity window and a supersession history, so retirement is recorded rather than
destructive: `taste history` walks the edges and `taste drift --as-of <timestamp>` reports point-in-time
state. Retrieval follows approved links one hop from up to five seeds, keeps the twelve best results,
and always retains every effective never-rule.

</details>

<details>
<summary><b>How much of this runs without a live model or provider?</b></summary>

Most of it, and the repo says so plainly. The default P3 generator is the mechanical `baseline-p3`,
not a live model; optional cloud judging covers eligible borderline cases only and is visibly degraded
when unavailable. `tests/test_retrieval.py` and `tests/test_performance.py` use disclosed synthetic
vectors and embedders, while `tests/test_minilm.py` and `tests/test_runtime.py` are the real
`integration`-marked checks. No live provider quality or cohort evaluation is claimed — see
"Implemented boundaries" in `VARIANT.md`.

</details>

## What's never here

The owner's corpus (standards, decision records, rationale, persona-derived layers) lives in a private
repository and represents the system's learned knowledge — publishing them would publish the person.

Each trial cycle: corpus pruned → keepers stay private → mechanics worth sharing land here via the
publish decision. `.gitignore` enforces this by excluding `data/`, `*.db`, `*.db-wal`, and `*.db-shm`.

**Owner amendment — 2026-10-12:** the original E3/no-interview setting conflicted with the locked
Contract v1. The owner chose v1 as authoritative, so this variant now uses E1/adaptive interview.
Cohort metadata and comparisons must disclose the changed E axis. (Recorded in `VARIANT.md`.)

---

**Part of the public TASTE cohort** — [taste-1-public](https://github.com/DGFcorporations/taste-1-public)
(control) · [taste-2-public](https://github.com/DGFcorporations/taste-2-public) (semantic-heavy) ·
[taste-3-public](https://github.com/DGFcorporations/taste-3-public) (temporal graph)

More from the owner: <https://github.com/DGFcorporations>

*This repository currently contains no `LICENSE` file, so no reuse rights are granted by it.*
