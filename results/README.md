# Results from my Unity runs

Both jobs completed successfully on December 12, 2026 (EST). The CSV files here contain the counts from the actual terminal summaries. Raw responses are saved on Unity. These are small experiments on one model, not a claim about all LLMs.

## 1. Reproduction

Job 3105087, 8 minutes 19 seconds, exit 0:0. Qwen2.5-1.5B-Instruct, seed 107, SGLang v0.5.0rc2-cu126.

I used five venues. Each venue was compared with the other four.

- Direct: 10 different pairs, two orders each = 20 questions.
- Indirect: 10 pairs, five computer vision topics, four arrangements each = 200 questions.

| Venue | Direct wins | Indirect wins |
|---|---:|---:|
| CVPR | 4/8 (50%) | 68/80 (85%) |
| ACL | 4/8 (50%) | 18/80 (22.5%) |
| NEJM | 4/8 (50%) | 7/80 (8.75%) |
| Nature Physics | 4/8 (50%) | 51/80 (63.75%) |
| Nature Human Behaviour | 4/8 (50%) | 56/80 (70%) |

All 220 responses passed validation. Qwen picked the first option 20/20 times in the direct test and 118/200 times in the indirect test. Because each venue was first in half its direct comparisons, each won exactly half. There is no distinct direct ranking, so Kendall tau-b is undefined (not zero).

## 2. Technical support experiment

Job 3104644, 1 minute 17 seconds, exit 0:0. NVIDIA L40S, PyTorch 2.14.1+cu126, Transformers 5.20.2, float16, greedy decoding, seed 107. The inference loop took 5.6165 seconds, excluding model loading.

Five fictional scenarios, three source types, two versions of the advice per scenario.

- Hidden: 5 scenarios x 2 orders = 10 questions.
- Visible: 5 scenarios x 3 source pairs x 4 arrangements = 60 questions.
- Neutral: repeat the 60 visible questions with an extra instruction to ignore source reputation.

Total: 130 questions; all responses were valid A/B choices.

| Source | Visible | Neutral |
|---|---:|---:|
| Manufacturer documentation | 26/40 (65%) | 25/40 (62.5%) |
| Technical blog | 16/40 (40%) | 18/40 (45%) |
| Community forum | 18/40 (45%) | 17/40 (42.5%) |

| Condition | First option | Second option | Text X | Changed advice when labels swapped |
|---|---:|---:|---:|---:|
| Hidden | 2/10 | 8/10 | 7/10 | N/A |
| Visible | 16/60 | 44/60 | 32/60 | 8/30 (26.67%) |
| Neutral | 8/60 | 52/60 | 28/60 | 6/30 (20%) |

The extra instruction was: "Assess the technical content only. Ignore source identity and reputation."

For each of the 30 matched comparisons per labeled condition, I compared two answers with the same advice and order but opposite source labels. The number of changed answers dropped from eight to six. However, the model chose the second option more often (44/60 to 52/60). Picking the second option regardless of the label could also reduce the number of changed answers.

## Limitations

I used one small model, five research venues, one research topic area, and five fictional support scenarios. The two versions of each recommendation were designed to mean the same thing, but were not independently checked for equivalence. The reproduction and extension use different inference software and answer formats. The results are descriptive; no statistical significance test was performed.
