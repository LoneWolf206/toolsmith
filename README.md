# toolsmith

Can a small local LLM get better at data cleaning by building its own library of tools?

## Benchmark
Clean datasets are corrupted on purpose (mixed date formats, category typos,
fake missing-value codes), so every task has a known correct answer.
Agents are scored on **repair rate** (corrupted cells fixed) and
**damage rate** (clean cells broken).

## Baseline (qwen3.5:9b, no library, 20 tasks)
| Metric | Score |
|---|---|
| Repair | 40.7% ± 24.8 |
| Damage | 1.0% |
| Dates | 56.4% |
| Category typos | 1.8% |
| Missing sentinels | 77.6% |

## Run it
pip install -r requirements.txt
ollama pull qwen3.5:9b
python run_baseline.py