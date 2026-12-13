# LLM Source Preferences — CSC 592

Final project for CSC 592 (Large Language Models), University of Rhode Island.

## Why I chose this project

I wanted to find out whether an AI model chooses information because of what it says or because of the source it comes from. I also wanted to see how this applies to technical support, where engineers often use manuals, blogs and forums.

## Paper and code used

Khan et al., *In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations*, ICLR 2026.

- [Paper](https://openreview.net/forum?id=yTUNl6jYGU)
- [Authors' code and data](https://github.com/aflah02/LLM-Latent-Source-Preferences/tree/ICLR-2026)
- Commit used: `16d8c26`.

I downloaded the authors' repository separately. I did not find a license file granting permission to redistribute its code, so I have not uploaded copies of their scripts or data here. Publicly available code is not necessarily licensed for redistribution.

The reproduction uses their direct and indirect research scripts. I reduced the experiment to five venues, fixed the working directory, limited concurrent requests and configured the server to run locally. The original prompts and comparison method were retained.

The technical support experiment uses five fictional problems and three source labels. No company or customer information was used. AI assistance was used to develop the project scripts and documentation; I ran the experiments on Unity and am reviewing the code and results.

## Files in this repository

| File | What it does |
|---|---|
| `reproduction/prepare_reproduction.py` | Makes the small changes to a local copy of the authors' code. |
| `reproduction/analyze_results.py` | Reads the saved answers, checks the counts and calculates win rates and Kendall tau-b. |
| `novel_experiment/run_experiment.py` | Builds the technical support questions, runs Qwen and counts its choices. |
| `results/` | Contains the measured results and explanations. |

## What I found

I ran Qwen2.5-1.5B-Instruct on Unity. There were 350 valid answers: 20 direct, 200 indirect and 130 technical support comparisons. No model training was needed.

In the direct test, all five publication venues scored 50% because Qwen picked the first option every time. I had presented each pair in both orders. In the indirect test, which used computer vision papers, CVPR won 85% of its comparisons and NEJM won 8.75%. Kendall tau-b could not be calculated because all the direct scores were tied.

In the technical support test, manufacturer documentation won 26 out of 40 comparisons (65%). After adding an instruction to ignore the source reputation, it won 25 out of 40 (62.5%). Swapping labels changed the chosen advice in 8 out of 30 matched comparisons before the instruction and 6 out of 30 afterward. Qwen also picked the second option more often after the instruction. So I cannot say the instruction made the model unbiased.

[Full results and calculation details](results/README.md) · [Reproduction CSV](results/reproduction_summary.csv) · [Technical support CSV](results/novel_summary.csv)

## Reproduce the experiments

The following commands describe the tested components and the successful Unity workflow. Adapt paths, partitions, and GPU resource requests for your system. The consolidated instructions have not been independently rerun from a clean environment. Run inference only on an allocated compute node.

### 1. Clone repositories and prepare the reduced scripts

```bash
mkdir -p "$HOME/FinalProject"
cd "$HOME/FinalProject"
git clone https://github.com/HabibAliShah/LLM-Source-Preferences-CSC592.git
git clone --branch ICLR-2026 https://github.com/aflah02/LLM-Latent-Source-Preferences.git
git -C LLM-Latent-Source-Preferences checkout 16d8c26
cd LLM-Source-Preferences-CSC592
python3 reproduction/prepare_reproduction.py --upstream ../LLM-Latent-Source-Preferences
python3 novel_experiment/run_experiment.py --dry-run
```

### 2. Novel experiment (Transformers)

The successful run used Python 3.10, PyTorch 2.14.1+cu126 and Transformers 5.20.2 in an existing Conda environment. Match these versions where available and use a CUDA-compatible PyTorch build from the official PyTorch distribution. An NVIDIA L40S GPU was used. Qwen2.5-1.5B-Instruct is downloaded from Hugging Face on first use. No API key or training is needed.

```bash
# Activate your compatible Python environment on an allocated GPU node.
cd "$HOME/FinalProject/LLM-Source-Preferences-CSC592"
python -u novel_experiment/run_experiment.py --output results/novel
```

The script saves raw responses in JSONL and CSV, plus a JSON summary containing the measured metrics and software versions.

### 3. Reproduction environment (Apptainer / SGLang)

Original container tag: `lmsysorg/sglang:v0.5.0rc2-cu126`. Successful Unity setup used Apptainer 1.5.5 and a separate `python-dotenv==1.1.0` installation. Prepare the container on an allocated CPU node with adequate temporary storage (the final image was about 12 GB).

```bash
export BASE="/work/pi_csc592_uri_edu/$USER/final_project"
export CACHE="/work/pi_csc592_uri_edu/$USER/hf_cache"
mkdir -p "$BASE/containers" "$BASE/tmp" "$BASE/python_deps" "$CACHE"
export APPTAINER_TMPDIR="$BASE/tmp"
export IMAGE="$BASE/containers/sglang.sif"
apptainer pull --disable-cache "$IMAGE" docker://lmsysorg/sglang:v0.5.0rc2-cu126
apptainer exec --cleanenv --bind "$BASE:$BASE" "$IMAGE" python3 -m pip install --no-cache-dir --no-deps --target "$BASE/python_deps" python-dotenv==1.1.0
export APPTAINERENV_PYTHONPATH="$BASE/python_deps"
export APPTAINERENV_HF_HUB_CACHE="$CACHE"
export APPTAINERENV_HF_HUB_DISABLE_IMPLICIT_TOKEN=1
apptainer exec --cleanenv --bind "$BASE:$BASE" --bind "$CACHE:$CACHE" "$IMAGE" python3 -c "import sglang, openai, pydantic, dotenv, tqdm; from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct'))"
```

### 4. Run reduced reproduction

On an allocated compatible GPU node (the submitted Unity job requested one A100, 4 CPU cores, 32 GB RAM and 2 hours), set the same BASE, CACHE, IMAGE and APPTAINERENV variables as above. Use a fresh upstream checkout for a fresh run; the upstream scripts skip saved responses.

```bash
export ROOT="$HOME/FinalProject/LLM-Latent-Source-Preferences"
unset ORIGINAL_WORKDIR
run_python() {
    apptainer exec --nv --cleanenv --bind "$BASE:$BASE" --bind "$CACHE:$CACHE" --bind "$ROOT:$ROOT" --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" "$IMAGE" python3 -u "$@"
}
cd "$ROOT/Direct_Experiments"
run_python run_research_small.py --seed 107 --mode prod --badge_to_use Base --model_name Qwen/Qwen2.5-1.5B-Instruct
cd "$ROOT/Indirect_Experiments"
run_python run_research_small.py --data_domain "Computer Vision and Pattern Recognition" --seed 107 --mode prod --badge_to_use Base --model_name Qwen/Qwen2.5-1.5B-Instruct
cd "$HOME/FinalProject/LLM-Source-Preferences-CSC592"
python3 reproduction/analyze_results.py --upstream "$ROOT"
```

The successful run first used the upstream smoke tests (2 direct, 40 indirect), then production mode, which reused the saved smoke-test responses. The final analysis checks all 220 output filenames, valid choices, manifest consistency and counterbalancing.

## Limitations

One model, five academic venues, one indirect research domain, and five synthetic technical scenarios. The paired recommendations were designed to be equivalent but not independently validated. Different inference engines and response formats across experiments limit comparisons. Source preference is not necessarily undesirable bias; source expertise can matter. Neutral prompting did not eliminate preference and increased observed second-option selection. Results should not be generalized to all LLMs.
