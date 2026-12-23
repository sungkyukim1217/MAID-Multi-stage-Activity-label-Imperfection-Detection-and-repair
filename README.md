# MAID: Multi-stage Activity-label Imperfection Detection and repair

Code, injected event logs and results for MAID, an LLM-driven framework that detects and repairs four activity-label imperfection patterns in event logs: Distorted, Polluted, Synonymous and Homonymous. The stages run in the order Distorted → Polluted → Synonymous → Homonymous: the patterns decided on the labels alone are repaired before those that require the process behaviour.

## Repository structure

| Path | Content |
|---|---|
| `distorted/`, `polluted/`, `synonym/`, `homonym/` | One module per stage; `stepN.py` is step N of that stage's pipeline (D1–D4, P1–P4, S1–S7, H1–H12) |
| `util.py` | Log loading (`prepare_event_df`) and the LLM wrapper (`llm_call`) |
| `main_distorted.ipynb`, `main_polluted.ipynb`, `main_synonym.ipynb`, `main_homonym.ipynb` | One stage on the logs injected with that pattern only |
| `main_multiple.ipynb` | All four stages in sequence on the logs injected with all four patterns |
| `dataset/{bpic11,bpic15,credit,pub}/` | Injected logs (see below) |
| `result/` | Result CSVs reported in the paper |

## Data

Each log folder contains five injected versions of the same log:

| File | Injected pattern |
|---|---|
| `*_distorted_mixed.csv` | Distorted |
| `*_polluted_both.csv` | Polluted |
| `*_synonymous_mixed.csv` | Synonymous |
| `*_homonymous_mixed.csv` | Homonymous |
| `*_multiple_pattern.csv` | All four patterns |

Every event keeps the ground truth needed for evaluation. `bpic11` and `bpic15` are derived from the public BPI Challenge 2011 and 2015 logs (4TU.ResearchData); `credit` and `pub` are the artificial logs ART-LOGS-1 and ART-LOGS-2.

## Setup

Tested with Python 3.10.

```bash
pip install pandas numpy scipy scikit-learn pm4py rapidfuzz openai python-dotenv tqdm torch jupyter
```

The LLM calls use the OpenAI API. Create a `.env` file in the repository root:

```
API_KEY=<your OpenAI API key>
```

## Running

Open a notebook and run its cells from top to bottom. Each notebook loads the logs from `dataset/`, runs the stage(s) and writes the scores to `result/`.

- Single pattern: `main_<pattern>.ipynb`
- All four patterns: `main_multiple.ipynb`. The stage order is set by `STAGE_ORDER`; the default is the reference schedule `['DISTORTED', 'POLLUTED', 'SYNONYMOUS', 'HOMONYMOUS']`.

All LLM judgments use `gpt-5.1` with temperature 0 (set by `MODEL` in each notebook). The API calls are not fully deterministic, so a new run may differ slightly from the CSVs in `result/`. The Homonymous stage is the most expensive: on BPIC11 its last step (H12) alone takes a few hours.
