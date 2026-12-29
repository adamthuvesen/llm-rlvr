# llm-rlvr

Single-turn GRPO improved text-to-SQL execution accuracy by **10.2 percentage points on Spider-dev**
and **6.1 points on BIRD-dev** over supervised fine-tuning (SFT) of `Qwen/Qwen2.5-Coder-3B-Instruct`.

Different SQL queries can answer the same question. This project trains LoRA adapters with
[TRL](https://github.com/huggingface/trl) and rewards queries that return the same results as
the reference SQL in a read-only SQLite sandbox. Training uses `guard_trivial_empty=True` to
withhold match credit when both queries return no rows.

## Result

| Benchmark | Base | SFT | GRPO | Gain vs SFT | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Spider-dev | 0.625 | 0.678 | **0.779** | **+10.2pt** | 3 seeds, 95% CI excludes zero |
| BIRD-dev | 0.313 | 0.344 | **0.406** | **+6.1pt** | 3 seeds, 95% CI excludes zero |

All three stages use greedy decoding. Each prediction is checked on **one database**.
Two queries can agree on that database and disagree on others, so these scores do not
measure multi-database test-suite accuracy.

GRPO scores are means over **three training seeds** starting from the same SFT checkpoint.
The 95% Student’s *t* intervals for the gains reflect variation across those three runs only.
Gains use the [per-seed counts](results/public/headline_summary.json), so subtracting the
displayed scores can give a slightly different answer.

## Reproduce

With `uv`, Make and Python 3.14+, run these commands from the repository root.

```bash
make install
make demo
make eval
```

`make demo` scores two queries on a temporary SQLite database. One matches the reference.
`make eval` checks the [claim map](results/public/claims.json) and
[reproduction policy](results/public/provenance.json), then rebuilds the table and
confidence intervals from committed counts on CPU without loading a model.

To re-score predictions, restore the external completions, score reports and databases,
then run `make eval-full`. Training requires GPU dependencies.
See the runbook for [re-scoring](docs/internal/runbook.md#reproduce-reported-numbers) and
[GRPO training](docs/internal/runbook.md#grpo-training).

- [Reproducibility manifest](docs/internal/artifacts.md) with dataset pins, adapter identities,
  the near-binary reward ablation and the Llama-3.2-3B control
- [Architecture](docs/architecture.md) and [adding a task](docs/harness.md)
- [Papers and related projects](docs/references.md)

The code is [MIT licensed](LICENSE). Spider is CC-BY-SA-4.0, BIRD-dev is CC-BY-NC-4.0
and the vendored evaluator is Apache 2.0.
