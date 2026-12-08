# penpal-reception

Stimulus pipeline, model-judge evaluation, and statistical analysis for the
PenPal round-2 **reception task**: given a 3–4 turn story prefix, judges pick
the best continuation in a binary forced choice between the turn that was
actually written and a fresh, quality-controlled, length-matched AI alternative
drawn from three non-original generator models. Used by the Decision Making
exam (Luce / choice noise), the EACL SRW model-judge paper, and the PenPal
production-vs-reception paper.

The app side lives in Co-narratives (`human-ai/src/reception/` and
`human-human/src/reception/`, one branch).

## Pipeline steps

| Script | Spec | Output |
|---|---|---|
| `01_export_firestore.py` | A1 | `data/raw/firestore/*.jsonl` (read-only REST export, `gcloud` auth) |
| `02_build_targets.py` | A1–A3 | `data/interim/<v>/{turns,stories,targets}.parquet` (120 targets across 98 stories: 40 `A_HH`, 40 `A_HA`, 40 `B`) |
| `02b_grammar_fix.py` | A3b | minimal spelling/grammar normalization of human display turns (`gpt-4.1`) and 3-model generator slot assignment |
| `03_generate.py --mode dry-run\|mock\|run` | A4 | `requests.jsonl` (exact payloads), `samples_raw.jsonl` (4 draws × 3 non-original models per target) |
| `04_qc_normalize.py` | A4 QC, A5 | `samples.parquet` (refusal/echo/seam QC and normalization) |
| `05_optionsets.py` | A6, A7 | `optionsets.parquet`, `stims.parquet` (±5% length caliper, near-duplicate filter) |
| `06_lists_freeze.py` | A8, A9 | `data/stimuli/<v>/{client,analysis}` (frozen lists + 1,129 binary pairs in `v1.3`) |
| `07_publish.py` | A9 | copies `client/` to the reception apps' `public/reception/<v>/` |
| `11_system1_judges.py --mode dry-run\|mock\|run --items frozen\|pool\|both` | D (System-One) | `data/judges/<v>/<tag>_<context>/`: hosted Jev or local [Kev](https://github.com/jaredpalmer/kev) on every binary pair in both option orders (`order_probs.parquet`, `option_probs.parquet`, `target_table.parquet`, `judge_trials.parquet`, `summary.json`) |
| `12_choice_prompt_judges.py` | D (HF LMs) | `data/judges/<v>/<tag>_<format>/`: next-token `A`/`B` choice probabilities from Hugging Face causal LMs (e.g., OLMo-2 7B/32B base/SFT/DPO/Instruct, Gemma-4-31B base/IT) in `plain` and `chat` formats |
| `13_score_markers.py --step prepare\|surprisal\|embed\|merge` | A7 markers | `data/markers/<v>/markers.parquet`: EMNLP markers per option (`novelty_g31b`/`g12b` via base Gemma-4, `sem_dist_prev` via `QZhou-Embedding`, `valence` & `valence_mismatch` via `mpnet`) |
| `14_surface_measures.py` | Surface baseline | `data/markers/<v>/surface.parquet`: `n_chars`, `word_len`, `zipf`, `ttr`, `stop_share`, `punct_per_word`, `flesch`, `lex_novelty_full` |

### Quick commands

```bash
python -m pytest tests          # includes a parity test against the app's TypeScript echo removal
python scripts/03_generate.py   # dry run: writes the exact requests, no API calls
python scripts/03_generate.py --version dev --mode mock && \
  python scripts/04_qc_normalize.py --version dev && \
  python scripts/05_optionsets.py --version dev --similarity lexical && \
  python scripts/06_lists_freeze.py --version dev --force      # full pipeline on fake samples
```

API keys go in `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_API_KEY`,
`OPENROUTER_API_KEY`, `GEMINI_API_KEY`, and `JEVMODEL_API_KEY` for hosted Jev).

## Analysis (R / Quarto)

The model-judge analysis for `v1.3` (`Jev 1.14`, `Kev-27B`, `Kev-9B`, `Kev-4B`)
lives in `analysis/srw_judge_markers.qmd`. It fits REML linear mixed-effects
models (`y ~ ... + alt_model + (1 | story_id / target_id)`) with 500-draw
stratified story-cluster bootstrap 95% CIs on the explained shares, and writes
tables to `analysis/out/`.

```bash
quarto render analysis/srw_judge_markers.qmd
```

This builds both `analysis/srw_judge_markers.html` (self-contained) and
`analysis/srw_judge_markers.pdf` (via `xelatex`). An earlier Python notebook
prototype is archived in `analysis/_python_prototype/`.

## Stimulus & fidelity notes (`v1.3`)

- **Corpus (`v1.3`):** 120 targets at turn index 4 or 5 from 98 eligible
  round-1 stories (32 `HH`, 66 `HA`), split evenly into 40 `A_HH` (real human,
  `HH`), 40 `A_HA` (real human, `HA`), and 40 `B` (real AI, `HA`), yielding
  1,129 binary pairs (`A_HA`: 417, `A_HH`: 382, `B`: 330).
- **Generator lineup (`v1.3` vs. round 1):** Fresh alternatives in `v1.3` are
  sampled from 3 non-original models per target in the 2026 four-model pool
  (`gpt-5.5`, `claude-sonnet-5-5`, `llama-4-maverick`, `qwen4-max`). Real `B`
  turns are the in-situ round-1 AI turns from the 2025 lineup below and are
  never paired against their own slot.
- **Round-1 HA live slots (verified against Co-narratives `main` and Cloud Run audit logs):**
  - Slot 1: `gpt-4o` (not `gpt-4.1`; `models.ts` read `MODEL1_MODEL_NAME`).
  - Slot 2: `claude-sonnet-4-5-20250929` (never Claude 3.5).
  - Slot 3: `meta-llama/Llama-3.3-70B-Instruct`.
  - Slot 4: `qwen/qwen-2.5-72b-instruct` (live used the HF router; later routed via OpenRouter).
- **Prompt & preprocessing fidelity:**
  - Live system prompt = `llmPrompt` + pacing note, then `.trim()`; pacing number = `interaction_count - 1`.
  - Slots 2–4 saw the current user turn **twice** (client history already ends with it; the server appends `userInput` again). Reproduced for Type `B`.
  - Echo removal: server bag-of-words cosine (`> 0.85`) then client prefix strip (preserving any leading `", "` left by the server slice).
  - HA stories before revision `00079` (`2025-10-21 14:43 UTC`) ran other models and are excluded.
  - Type `A` (real human turns) uses the AA simulation protocol (`penpal-coling`), whose prompt differs slightly from the live one (dedented, mentions headings/`"#"`).

Never edit a frozen `data/stimuli/<v>/`; publish fixes as a new version.
