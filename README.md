# toolsmith

**Can a small local LLM get better at a job by writing, verifying and reusing its own tools, without any retraining?**

toolsmith is an agent built on a **frozen 9B model** (`qwen3.5:9b`, running locally via Ollama) that cleans messy tabular data. During training it writes Python helper functions; a verifier keeps only the ones that measurably help without damaging data; at test time the agent reuses this growing **tool library**. The model's weights never change: all the learning lives in a library of readable, tested Python code.

**Headline result:** on 60 held-out tasks, the best learned library raises repair from **48.6% → 71.5%** (+23.0 points, 95% CI +18.1 to +27.8) while cutting damage from 0.60% to 0.01%. On the same tasks, the 9B model + library also outperforms a 120B model without one.

---

## How it works

```
clean data ──► corrupt.py ────► messy data + answer key
                                       │
                 ┌─────────────────────┘
                 ▼
     agent (9B model) sees a summary of the messy data
     + the tool library ──► writes clean(df) ──► sandbox runs it
                 │                                   │
                 │◄── error message, retry (×3) ─────┤
                 │                                   ▼
                 │                         score: repair rate + damage rate
                 ▼
   TRAINING ONLY: graded feedback ("City: 27% fixed; still wrong: 'Seatlte'")
                  → improved versions (×2) → helpers extracted
                  → curator verifies each helper on 30 validation tasks
                  → only tools that beat the library's current best,
                    with ZERO damage, are saved
```

**Benchmark.** A clean dataset (Kaggle Superstore Sales, ~9.8k rows) is corrupted on purpose, so every cell has a known correct answer:
- **dates**: mixed formats (`2017-11-08`, `08/11/2017`, `11/08/2017`, `Nov 08, 17`, Unix timestamps)
- **category typos**: case, whitespace, dropped and swapped letters (`Seatlte`, `' Houston'`)
- **missing-value sentinels**: `-999`, `'N/A'`, `'?'`, `''`

Two metrics, because either alone can be gamed:
- **repair rate**: fraction of corrupted cells fixed correctly
- **damage rate**: fraction of already-correct cells the agent broke

**Fair evaluation.** Training (seeds 100–179), validation (500–529) and test (0–59) tasks never overlap. Test runs use the same prompt as the baseline; only the library differs. Every comparison is **paired** (same 60 tasks), with 95% confidence intervals.

---

## Results (60 paired test tasks)

| Setup | Repair | vs baseline (95% CI) | Wins / losses | Damage |
|---|---|---|---|---|
| Baseline: 9B, no library | 48.6% | | | 0.60% |
| 9B + thinking mode (20 tasks) | 47.5% | +0.7 (−6.2, +7.6) | 6 / 8 | 0.01% |
| D: verifier v2, no training pressure | 51.8% | +3.3 (−0.6, +7.1) | 17 / 18 | 0.13% |
| B: replication (different training tasks) | 55.7% | +7.1 (+2.8, +11.5) | 29 / 9 | 0.29% |
| A: first library | 57.6% | +9.0 (+4.3, +13.8) | 28 / 15 | 0.19% |
| C: A + B merged by the curator | 61.3% | +12.7 (+6.8, +18.7) | 42 / 10 | 0.01% |
| E: training with pressure + feedback | 65.7% | +17.2 (+11.4, +22.9) | 48 / 10 | 0.16% |
| **F: A + B + E merged** | **71.5%** | **+23.0 (+18.1, +27.8)** | **51 / 3** | **0.01%** |

**By corruption type (baseline → F):** dates 74% → **94%**, sentinels 73% → **100%**, typos 5% → **23%**.

**Small model + tools vs big model** (34 shared tasks): 9B + library F **66.1%** vs gpt-oss-120b without a library **48.8%** (+17.3 ± 3.7, 26 wins / 2 losses), at ~21 s per task.

---

## Key findings

1. **It works, and it replicates.** Two libraries trained independently on different tasks (A, B) both beat the baseline significantly.
2. **Merging libraries through the verifier beats each parent.** C beats A and B; F beats every library. Different training runs learn different skills (B: dates; E: sentinels), so merging combines them. Without it, what a library becomes depends on which tools it happened to learn first (path dependence).
3. **Self-improvement needs pressure.** Once existing tools "just work", the agent stops writing reusable code (library D learned 1 tool in 40 tasks). Requiring general helpers plus graded feedback during training fixed this: E beats D by **+13.9 points** (50 wins / 6 losses).
4. **Feedback leads to discovery.** Told that `-999` values were still wrong, the agent wrote a `-999` detector; verified and reused, it took sentinel repair from 73% to **100%** on unseen tasks.
5. **…but not everything is discoverable.** The agent never found fuzzy matching for typos. A tool claiming "Levenshtein distance" was really a hardcoded typo list, and the model wrote that it believed fuzzy matching needed external libraries. It didn't know `difflib` is built into Python.
6. **Tools beat thinking.** Thinking mode gave no measurable gain at ~12× the time. A verified tool is reasoning paid for once and reused for free.

### Failure modes found (and fixed) along the way
- **Redefinition:** the agent rewrote library tools (often worse) and its copies overrode the verified ones → library code now loads *after* the agent's code.
- **Interface mismatch:** tools written for single values were called on whole columns → an adapter makes every tool accept either.
- **Cramming:** the agent hardcodes the few errors it can see instead of writing general fixes.
- **Misleading descriptions:** a whitespace tool labelled "product name" was never used where it helped → descriptions are now rewritten from verification evidence ("Verified on: City, State").
- **Bloat:** aliases and near-duplicates → the verifier only admits tools that beat the library's current best, and retires dominated tools.

### Limitations
- One dataset and three corruption types so far; generalisation to new datasets and unseen error types is untested.
- Training uses an answer key (synthetic corruption). Verifying tools on real data without one is an open problem.
- One model family for the main results; the 120B comparison covers 34 tasks.

---

## Run it

```powershell
pip install -r requirements.txt
ollama pull qwen3.5:9b

python run_baseline.py                        # run the benchmark (see main() at the bottom)
python train_library.py                       # train a library
python merge_libraries.py libA libB           # merge libraries through the curator
python compare.py base.csv library.csv        # paired comparison with 95% CI
```

API keys (only needed for hosted models) live outside the repo in `~/.tooklit_secrets/.env`.

## Project structure

| File | Purpose |
|---|---|
| `corrupt.py` | corrupts clean data reproducibly (seeded) and records an answer key |
| `score.py` | repair rate, damage rate, per-type breakdown |
| `agent.py` | the agent: data summary → code → sandbox → retries (+ training-only feedback) |
| `llm.py` | model client: Ollama (local), Groq, Cerebras |
| `sandbox.py` | runs model-written code in a separate process with a timeout |
| `library.py` | tool storage, value/column adapter, prompt rendering |
| `curator.py` | verifier v2: beat-the-library, zero damage, champion vs challenger |
| `train_library.py` | training loop with optional pressure and feedback |
| `merge_libraries.py` | merges libraries through the curator |
| `run_baseline.py` | runs the 60-task test with or without a library |
| `compare.py` | paired comparison of two result files |
