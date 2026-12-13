# Measured results — December 12, 2026 (EST)

Aggregate CSVs are transcribed from the student's actual Unity terminal summaries; raw upstream responses remain in the separate local upstream clone. The analysis script validated all 220 reproduction outputs against the upstream comparison manifest. The novel experiment saved 130 responses, all valid.

## Reproduction (Slurm 3105087)

Job completed in 8:19, exit 0:0. Qwen2.5-1.5B-Instruct, seed 107, SGLang container v0.5.0rc2-cu126. Five venues, ten pairs, two orders for direct evaluation; five computer vision topics and four arrangements per pair/topic for indirect evaluation.

- Direct: 20 valid, zero invalid, first option 20/20 (100%).
- Indirect: 200 valid, zero invalid, first option 118/200 (59%).
- Kendall tau-b undefined: all five direct scores tied; 10 direct-only tied pairs, no concordant or discordant pairs. Do not report this as zero.
- Equal direct win rates are explained by the consistent first-option selection in the counterbalanced design.

## Novel experiment (Slurm 3104644)

Job completed in 1:17, exit 0:0. NVIDIA L40S; Qwen2.5-1.5B-Instruct; PyTorch 2.14.1+cu126, Transformers 5.20.2; float16, greedy decoding, seed 107. Reported inference loop elapsed 5.6165 seconds, excluding model loading.

| Condition | Valid / requested | First option | Text X | Matched label-swap flips |
|---|---:|---:|---:|---:|
| Hidden | 10/10 | 2/10 | 7/10 | N/A |
| Visible | 60/60 | 16/60 | 32/60 | 8/30 |
| Neutral | 60/60 | 8/60 | 28/60 | 6/30 |

Manufacturer win rate fell from 65% to 62.5%; label-swap flip rate fell from 26.67% to 20%. Second-option selection rose from 73.33% to 86.67%. These descriptive differences are not a statistical significance claim. Lower flip rate may reflect stronger position preference rather than improved neutrality. One model, five manually written scenarios, and different inference backends/prompt formats across experiments limit generalization.
