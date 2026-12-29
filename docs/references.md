# Text-to-SQL references

- Shao et al., [_DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models_](https://arxiv.org/abs/2402.03300), 2024.
- Wen et al., [_Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs_](https://arxiv.org/abs/2506.14245), 2025.
- Hu et al., [_LoRA: Low-Rank Adaptation of Large Language Models_](https://arxiv.org/abs/2106.09685), 2021.
- Hui et al., [_Qwen2.5-Coder Technical Report_](https://arxiv.org/abs/2409.12186), 2024.
- Yu et al., [_Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task_](https://arxiv.org/abs/1809.08887), 2018.
- Li et al., [_Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs_](https://arxiv.org/abs/2305.03111), 2023.
- Zhong et al., [_Semantic Evaluation for Text-to-SQL with Distilled Test Suites_](https://aclanthology.org/2020.emnlp-main.29/), 2020.

## Related projects

[grpo-decomp](https://github.com/adamthuvesen/grpo-decomp) asks whether GRPO helps a
model solve new problems or solve familiar ones more reliably.

The [Esme retrospective](https://github.com/adamthuvesen/esme-pretrain/blob/main/docs/retrospective.md)
covers the three related projects below.

- [esme-pretrain](https://github.com/adamthuvesen/esme-pretrain) trains `Esme-214M-Base` from scratch.
- [esme-posttrain](https://github.com/adamthuvesen/esme-posttrain) adapts the base model with SFT, DPO and RLVR.
- [llm-infer](https://github.com/adamthuvesen/llm-infer) serves and benchmarks the exported checkpoints.
