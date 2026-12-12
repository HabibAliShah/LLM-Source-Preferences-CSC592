# LLM Source Preferences — CSC 592

Final project for CSC 592: Large Language Models, University of Rhode Island.

## Research question

Do language models choose information based only on its content, or does the identity of the source influence their choices?

## Project scope

This project will reproduce a small part of the academic-source preference experiment and extend it to synthetic industrial technical support scenarios.

- Reproduction: Qwen2.5-1.5B-Instruct, five research venues, direct and indirect comparisons, counterbalanced option order, source selection rates and Kendall's tau.
- Extension: compare equivalent troubleshooting recommendations attributed to manufacturer documentation, technical blogs and community forums. Compare hidden and visible source labels, swapped labels and explicit neutral instructions.

## Original research

Khan et al., *In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations*, ICLR 2026.

- [Paper](https://openreview.net/forum?id=yTUNl6jYGU)
- [Original implementation](https://github.com/aflah02/LLM-Latent-Source-Preferences/tree/ICLR-2026)
- Upstream revision: `16d8c26` (ICLR-2026 branch).

The upstream implementation is cloned separately for local experiments. No upstream source or data is redistributed in this repository at this stage. Only synthetic technical examples will be used for the extension; no customer or company data will be included.

## Status

Work in progress. The upstream repository has been downloaded to Unity HPC. Environment setup, experiment execution, results, and tested reproduction instructions are not complete yet. No experimental findings are claimed here.
