# penpal-reception

Stimulus pipeline for the PenPal round-2 **reception task**: after writing,
participants pick the best continuation of short round-1 passages. One option
is the turn that was actually written; the others are fresh samples from the
same models under the same settings. Used by the Decision Making exam (Luce /
choice noise) and the PenPal paper (production vs reception).

The app side lives in Co-narratives (`human-ai/src/reception/` and
`human-human/src/reception/`, one branch).

## Steps

| Script | Spec | Output |
|---|---|---|
| `01_export_firestore.py` | A1 | `data/raw/firestore/*.jsonl` (read-only REST export, gcloud auth) |
| `02_build_targets.py` | A1–A3 | `data/interim/<v>/{turns,stories,targets}.parquet` |
| `03_generate.py --mode dry-run\|mock\|run` | A4 | `requests.jsonl` (exact payloads), `samples_raw.jsonl` |
| `04_qc_normalize.py` | A4 QC, A5 | `samples.parquet` |
| `05_optionsets.py` | A6, A7 | `optionsets.parquet`, `stims.parquet` |
| `06_lists_freeze.py` | A8, A9 | `data/stimuli/<v>/{client,analysis}` |
| `07_publish.py` | A9 | copies `client/` to both apps' `public/reception/<v>/` |
| `11_system1_judges.py --mode dry-run\|mock\|run --items frozen\|pool\|both` | D (model side) | `data/judges/<v>/<tag>_<context>/`: a System-One choice model ([Kev](https://github.com/jaredpalmer/kev) locally, or hosted Jev) on every binary trial in both option orders; `pool` adds the real turn vs every other usable sample of the target; simulated `judge_<tag>_<run>` trials in the C2 schema |

```bash
python -m pytest tests          # includes a parity test against the app's TypeScript echo removal
python scripts/03_generate.py   # dry run: writes the exact requests, no API calls
python scripts/03_generate.py --version dev --mode mock && \
  python scripts/04_qc_normalize.py --version dev && \
  python scripts/05_optionsets.py --version dev --similarity lexical && \
  python scripts/06_lists_freeze.py --version dev --force      # full pipeline on fake samples
```

API keys go in `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_API_KEY`,
`OPENROUTER_API_KEY`), same names as penpal-coling.

## Fidelity notes (verified against Co-narratives `main` and the Cloud Run audit log)

- **HA slot 1 was `gpt-4o`**, not gpt-4.1: `models.ts` reads
  `MODEL1_MODEL_NAME` (default `gpt-4o`) and the deployed env only set
  `OPENAI_MODEL_NAME`. Every sample records the snapshot the API reports.
- **HA slot 2 was `claude-sonnet-4-5-20250929` (Sonnet 4.5)**: never Claude 3.5.
- **HA slot 3 was `meta-llama/Llama-3.3-70B-Instruct` (Llama 3.3 70B)**.
- **HA slot 4 was `qwen/qwen-2.5-72b-instruct` (Qwen 2.5 72B)**.
- Live system prompt = `llmPrompt` + pacing note, then `.trim()`; pacing
  number = `interaction_count - 1`.
- Slots 2–4 saw the current user turn **twice** (client history already ends
  with it; the server appends `userInput` again). Reproduced for Type B.
- Echo removal: server bag-of-words cosine (> 0.85) then client prefix strip.
  The server slice can leave a leading `", "`; that is reproduced too.
- Qwen: live used the HF router; HF no longer serves it, so OpenRouter
  (logged per request).
- HA stories before revision 00079 (2025-10-21 14:43 UTC) ran other models
  (Claude 3.5 Haiku etc.) and are excluded.
- Type A (real human turns) uses the AA simulation protocol (penpal-coling),
  whose prompt differs slightly from the live one (dedented, mentions
  headings/"#").

Never edit a frozen `data/stimuli/<v>/`; publish fixes as a new version.
# penpal-reception
