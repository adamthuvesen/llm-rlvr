# llm-rlvr

![License](https://img.shields.io/github/license/adamthuvesen/llm-rlvr) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

llm-rlvr uses reinforcement learning to teach a language model to turn questions into SQL.

Different queries can answer the same question. To check an answer, the verifier runs
the model’s query and a reference query in a read-only SQLite sandbox. The model earns
a reward when the results match, except when both queries return no rows.

## Result

After supervised fine-tuning (SFT), single-turn GRPO improved the execution accuracy of
Qwen2.5-Coder-3B-Instruct by **10.2 percentage points on Spider-dev** and
**6.1 points on BIRD-dev**.

| Benchmark | Base | SFT | GRPO | Gain vs SFT | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Spider-dev | 0.625 | 0.678 | **0.779** | **+10.2pt** | 3 seeds, 95% CI excludes zero |
| BIRD-dev | 0.313 | 0.344 | **0.406** | **+6.1pt** | 3 seeds, 95% CI excludes zero |

Execution accuracy measures how often the two queries return the same result. Each pair
is tested on **one database**, so a wrong query can pass by coincidence. All evaluations
used greedy decoding.

Each GRPO score is the mean of **three runs** with different random seeds.
All three started from the same SFT checkpoint. The 95% confidence
intervals reflect only the variation across those runs. Gains use the
[original counts](results/public/headline_summary.json) before rounding.

## Reproduce

From the repository root, run these commands with Make, `uv` and Python 3.14 or later.

```bash
make install
make demo
make eval
```

`make demo` scores two queries on a small SQLite database. The second query should count shows
that sold at least 80 tickets. It uses `> 80` instead of `>= 80`, so it misses the show that
sold exactly 80. Without that show, the error would go undetected.

`make eval` recalculates the scores and confidence intervals from the committed counts
and checks the table above. It runs on CPU without loading a model or executing SQL.

To re-score the original predictions with `make eval-full`, first restore the model outputs,
score reports and databases stored outside this repository. Training requires a GPU.

## Documentation

- [Benchmark evidence](docs/internal/artifacts.md) lists dataset versions, adapters and controls.
  The [claim map](results/public/claims.json) links each result to its source files.
- [Runbook](docs/internal/runbook.md#reproduce-reported-numbers) explains how to re-score saved predictions
  and [train a GRPO adapter](docs/internal/runbook.md#grpo-training).
- [Architecture](docs/architecture.md) shows how training and evaluation share the SQL verifier.
- [Task guide](docs/harness.md) explains how to reuse the training code with your own task or model.
- [Further reading](docs/references.md) covers GRPO, text-to-SQL benchmarks and related projects.

---

The project uses the [MIT license](LICENSE). The vendored evaluator uses Apache 2.0.
Spider is licensed under CC-BY-SA-4.0 and BIRD-dev under CC-BY-NC-4.0.
