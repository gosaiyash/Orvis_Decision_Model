# Orvis Router - dataset + reference baseline

Small multi-head decision model for Orvis (route / knowledge_source / operation / time_dependency / tool_required).

## Files
| File | What it is |
|---|---|
| `ORVIS_ROUTER_BUILD_PROMPT.md` | The detailed prompt to give your coding agent (architecture, files, targets) |
| `data/router_dataset.csv` | Full dataset (3,273 rows, 6 columns) |
| `data/train.csv` `validation.csv` `test.csv` | 70/15/15 split, **grouped by template** so test wording is unseen |
| `data/challenge_test.csv` | 73 hand-written sentences, paraphrases/Hinglish/negations. Never train on it |
| `data/router_dataset_meta.csv` | Same rows plus `template_id` and `split` (for debugging) |
| `generate_dataset.py` | Template generator. Edit the templates/slots, rerun |
| `make_challenge_set.py` | Writes the challenge set |
| `quick_baseline.py` | NumPy-only reference model: train + evaluate + latency in one file |

## Run
```
pip install numpy scikit-learn
python generate_dataset.py            # optional: regenerate (--seed, --per-template, --per-route)
python make_challenge_set.py
python quick_baseline.py data         # trains in ~15 s, prints accuracy + latency
```
Set `OMP_NUM_THREADS=1` for the most realistic latency numbers.

## Improving accuracy
Read the errors, then add **new templates** (different wording) for the weak route in `generate_dataset.py`.
Each key verb/phrase should appear in at least 3 different templates. Add your own real commands too.

## Known limits
Reminders/alarms are under SYSTEM_COMMAND (time=SCHEDULED) and memory read/write under CHAT (knowledge_source=MEMORY)
because the route list has no REMINDER/MEMORY route yet. Negated commands ("do not delete ...") are labelled UNKNOWN on purpose.
Synthetic wording is cleaner than real speech: expect lower accuracy on your real logs until you add some.
