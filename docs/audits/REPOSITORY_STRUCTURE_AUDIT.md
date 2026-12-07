# Repository structure audit

Audit date 2026-12-07, commit `cfcaff8`. Inspiration taken from openai/whisper, stanford-crfm/mistral and
facebookresearch/detectron2: one importable package, thin runnable scripts, configs separate from code,
results separate from source, a short README that points to deeper docs.

## Decision on a full `src/qsfd/` move

A move of every module into `src/qsfd/{data,fraud_detection,security,...}` was evaluated and **not done in this run**.
Reasons: 72 tracked source files and 62 scripts import through `src.<module>`; tests, the LaTeX report generators and
`results/final/final_results.json` reference current paths; Layer 1, BB84 and IBM artifacts are validated and must not
change. A large unattended rename risks silent breakage for little scientific gain. Instead this run added packaging
(`pyproject.toml`, package name `qsfd`, import root `src`), kept new PQC code inside the existing layout, and records the
recommended future layout below so it can be done as one reviewed change.

## Top-level directories

| Path | Tracked files | Verdict | Note |
|---|---|---|---|
| `src/` | 72 | KEEP | importable code; `security/` already split into classical / pqc / qkd / integration / benchmarking / policy |
| `tests/` | 16 | KEEP | 300 tests |
| `scripts/` | 62 | KEEP (future: MOVE runnable experiments to `experiments/`) | `scripts/security/run_*.py` already follow the run_<experiment> pattern |
| `config/` | 6 | KEEP | YAML configs |
| `results/` | 95 + new `results/pqc/` | KEEP | raw and summary artifacts; see `results/RESULTS_MANIFEST.md` |
| `docs/` | 44 + new audits | KEEP | `docs/audits/`, `docs/reproducibility/`, `docs/research/pqc/` added |
| `report/` | 91 | KEEP | LaTeX report package (university / IEEE / Springer) |
| `reports/` | 192 | KEEP for now (future: MERGE into `results/layer1/` and `docs/`) | Layer 1 evaluation outputs and report source material; name collides conceptually with `report/` |
| `artifacts/` | 67 | KEEP | figures and Mermaid sources |
| `models/` | 10 | KEEP | small trained artifacts |
| `research/` | 2 tracked (3.1 MB on disk, mostly untracked) | KEEP the two notebooks; untracked scratch stays untracked | |
| `archive/` | 3 | KEEP | historical evidence, never deleted |
| `data/` | 8 (metadata only; 2.2 GB raw/processed ignored) | KEEP | datasets are git-ignored |
| `logs/` | 0 (ignored) | KEEP ignored | |
| root `*.docx` | 2 | KEEP | report deliverables; one had uncommitted user changes, left untouched |
| `layer1_context.md` | 1 | KEEP (future: MOVE to `docs/research/layer1/`) | |

Nothing was deleted.

## Recommended future layout

```
src/qsfd/        data/  fraud_detection/  security/{classical,post_quantum,qkd}/  integration/  common/
experiments/     run_<experiment>.py (moved from scripts/)
results/         layer1/ layer2/ pqc/ ibm_quantum/ integration/ final/
docs/  paper/ (= report/)  config/  tests/  notebooks/ (= research/*.ipynb)
```
Do it with `git mv` in one commit per package, fix imports with a codemod, and keep `src.` shims for one release.

## Secrets and hygiene

- `.gitignore` excludes `.env`, `kaggle.json`, `*.key`, `*.pem`, `secrets*`. `.env.example` contains only a placeholder.
- A scan of tracked files for IBM token patterns, private keys and API keys found nothing (see final report).
