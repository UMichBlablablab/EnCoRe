# Third-party material

The MIT license in `LICENSE` covers the code written for this project. The items below come
from other sources and keep their own terms.

## Code

- `scripts/evalprompt.py` is copied from SocialEval
  (https://github.com/thu-coai/SocialEval/blob/main/evalprompt.py).
- `scripts/run_gae.py` and `scripts/run_iae.py` are modified from the SocialEval originals
  (https://github.com/thu-coai/SocialEval).
- `scripts/prompt_cultural_bench.py` reuses code from KlearReasoner
  (https://github.com/Kwai-Klear/KlearReasoner/blob/main/benchmarks/inference.py).
- SFT is run with LLaMA-Factory (https://github.com/hiyouga/LLaMA-Factory), which is not
  included here.
- `scripts/RQ{1,2,3,4}.py` are from UniMoral (Kumar & Jurgens, ACL 2025).
- `scripts/classify_reasoning_types_batch.py`, `scripts/count_reasoning_types.py` and
  `scripts/count_reasoning_types_batch.py` are modified from the originals by Ray Tam at Appier
  Research (https://github.com/appier-research/language-matters).

## Data

- `data/reasoning-test/` is a subset of Global-MMLU (CohereLabs/Global-MMLU; Singh et al.,
  2025), selected by `scripts/build_evaluation.py`.
- `data/lid-validation/` contains model reasoning traces generated from Global-MMLU prompts,
  with our language identification annotations.
- `scripts/words` is an English word list used by `scripts/get_word_lid.py`.

We also use the following datasets in this work: Global-MMLU and Global-MMLU-Lite, Global PIQA (`mrlbenchmarks/global-piqa-nonparallel`),
MMLU-ProX, BIG-Bench Extra Hard, UniMoral, s1K-1.1 and s1K-claude-3-7-sonnet,
OpenMathReasoning, Kimi-K1.5-Distill-data, SwitchLingua, NLLB (`allenai/nllb`),
CulturalBench, SocialEval and CultureScope. Some scripts can also load
`PursuitOfDataScience/s1k-magistral-small-2506`, `AlaaAhmed2444/Macaron` and
`gentaiscool/codemixqa`; these are not part of the experiments in the paper.

The reasoning traces, SFT sets and evaluation outputs built from these sources are released
separately as the EnCoRe dataset (https://huggingface.co/datasets/Blablablab/EnCoRe); its
dataset card lists the license of each source.

## References

[Are Rules Meant to be Broken? Understanding Multilingual Moral Reasoning as a Computational Pipeline with UniMoral](https://aclanthology.org/2025.acl-long.294/) (Kumar & Jurgens, ACL 2025)

[BIG-Bench Extra Hard](https://aclanthology.org/2025.acl-long.1285/) (Kazemi et al., ACL 2025)

Chang, T. A., Arnett, C., Sadallah, A., Eldesokey, A., Kashar, A., Daud, A., ... & Čibej, J. (2025). Global PIQA: Evaluating Commonsense Reasoning Across 100+ Languages and Cultures. arXiv preprint arXiv:2510.24081.

Costa-Jussà, M. R., Cross, J., Çelebi, O., Elbayad, M., Heafield, K., Heffernan, K., ... & NLLB Team. (2022). No language left behind: Scaling human-centered machine translation. arXiv preprint arXiv:2207.04672.

[CulturalBench: A Robust, Diverse and Challenging Benchmark for Measuring LMs’ Cultural Knowledge Through Human-AI Red-Teaming](https://aclanthology.org/2025.acl-long.1247/) (Chiu et al., ACL 2025)

[Global MMLU: Understanding and Addressing Cultural and Linguistic Biases in Multilingual Evaluation](https://aclanthology.org/2025.acl-long.919/) (Singh et al., ACL 2025)

[MMLU-ProX: A Multilingual Benchmark for Advanced Large Language Model Evaluation](https://aclanthology.org/2025.emnlp-main.79/) (Xuan et al., EMNLP 2025)

Moshkov, I., Hanley, D., Sorokin, I., Toshniwal, S., Henkel, C., Schifferer, B., ... & Gitman, I. (2025). Aimo-2 winning solution: Building state-of-the-art mathematical reasoning models with openmathreasoning dataset. arXiv preprint arXiv:2504.16891.

[s1: Simple test-time scaling](https://aclanthology.org/2025.emnlp-main.1025/) (Muennighoff et al., EMNLP 2025)

Wang, R. (2025). The dataset distilled from Kimi-K1.5. HuggingFace dataset. [https://huggingface.co/datasets/wangrongsheng/Kimi-K1.5-Distill-data](https://huggingface.co/datasets/wangrongsheng/Kimi-K1.5-Distill-data)

Xie, P., Liu, X., Bie, Y., Chan, T. W., Song, Y., Wang, Y., ... & Chen, K. (2026). SwitchLingua: The First Large-Scale Multilingual and Multi-Ethnic Code-Switching Dataset. Advances in Neural Information Processing Systems, 38.

Zhang, J., Jiang, S., Guo, S., Chen, S., Xiao, Y., Feng, H., ... & Ma, H. (2025). Culturescope: A dimensional lens for probing cultural understanding in llms. arXiv preprint arXiv:2509.16188.

[SocialEval: Evaluating Social Intelligence of Large Language Models](https://aclanthology.org/2025.acl-long.1496/) (Zhou et al., ACL 2025)