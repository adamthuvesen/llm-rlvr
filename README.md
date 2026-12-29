# llm-rlvr

![License](https://img.shields.io/github/license/adamthuvesen/llm-rlvr) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

Single-turn GRPO raised text-to-SQL execution accuracy by **10.2 percentage points on
Spider-dev** and **6.1 points on BIRD-dev**. Both gains are relative to the same
supervised fine-tuning (SFT) checkpoint of `Qwen/Qwen2.5-Coder-3B-Instruct`.

Different SQL queries can answer the same question. The verifier runs the model’s SQL and
the reference query in a read-only SQLite sandbox and compares their results. During GRPO,
a match earns a reward unless both queries return no rows. This prevents the model from
earning that reward by always returning an empty result.

## Result

| Benchmark | Base | SFT | GRPO | Gain vs SFT | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Spider-dev | 0.625 | 0.678 | **0.779** | **+10.2pt** | 3 seeds, 95% CI excludes zero |
| BIRD-dev | 0.313 | 0.344 | **0.406** | **+6.1pt** | 3 seeds, 95% CI excludes zero |

Evaluation at each checkpoint used greedy decoding. Each score is the fraction of queries that matched
the reference result on **one database per question**. An incorrect query can pass if the
database lacks a case that exposes the error.

Each GRPO score averages **three runs** with different random seeds and the same SFT
checkpoint. The 95% confidence intervals for the gains reflect only the variation across
those runs. Gains are calculated from [the original counts](results/public/headline_summary.json)
before rounding.

## Reproduce

Run these commands from the repository root with Make, `uv` and Python 3.14 or later.

```bash
make install
make demo
make eval
```

`make demo` scores two queries. One fails because it uses `> 80` for “at least 80 tickets.”
It misses the show that sold exactly 80 tickets. Without that show, the error would go undetected.

`make eval` rebuilds the table and confidence intervals from the committed counts on CPU.
It checks the README against those counts without loading a model or running SQL.

To score the original predictions again, restore the saved model outputs, score reports
and databases, then run `make eval-full`. These files are external to the repository.
Training requires a GPU.

## Documentation

- [Dataset versions, adapters and controls](docs/internal/artifacts.md)
  and [the evidence behind each claim](results/public/claims.json)
- [Re-score predictions](docs/internal/runbook.md#reproduce-reported-numbers)
  or [train a GRPO adapter](docs/internal/runbook.md#grpo-training)
- [How training and evaluation share a verifier](docs/architecture.md)
  and [how to add a task](docs/harness.md)
- [Papers and related projects](docs/references.md)

The project uses the [MIT license](LICENSE). The vendored evaluator uses Apache 2.0.
Spider is licensed under CC-BY-SA-4.0 and BIRD-dev under CC-BY-NC-4.0.
