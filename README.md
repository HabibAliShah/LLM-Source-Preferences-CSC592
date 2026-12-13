# LLM Source Preferences — CSC 592

Final project for CSC 592: Large Language Models, University of Rhode Island.

## Research question

Does an LLM select information based only on its content, or does the source identity influence its choices?

## Original research

Khan et al., *In Agents We Trust, but Who Do Agents Trust? Latent Source Preferences Steer LLM Generations*, ICLR 2026.

- [Paper](https://openreview.net/forum?id=yTUNl6jYGU)
- [Original implementation](https://github.com/aflah02/LLM-Latent-Source-Preferences/tree/ICLR-2026)
- Upstream revision: `16d8c26` (ICLR-2026 branch).

The upstream code and data are cloned separately and not redistributed here. Our reduced reproduction changes the working directory, number of venues, server binding and concurrency, while retaining the authors' prompts, comparison logic and structured outputs. The extension uses original synthetic examples, without customer or company data. Initial implementation and documentation were developed with AI assistance; the student executed the experiments and is reviewing the code and results.

## Results

Both experiments ran successfully on Unity HPC: 350 valid responses, zero invalid. See [measured results and limitations](results/README.md), [reproduction rates](results/reproduction_summary.csv) and [novel experiment rates](results/novel_summary.csv).

- Reproduction: 20 direct and 200 indirect responses. Direct win rates all 50% because the model always selected the first option. Indirect CVPR win rate 85%; NEJM 8.75%. Kendall tau-b is undefined because the direct ranking is entirely tied.
- Extension: 130 responses across five synthetic scenarios. Manufacturer win rate 65% with visible sources and 62.5% with a source-neutral instruction. Label-swap flip rate fell from 26.67% to 20%, while second-option selection increased from 73.33% to 86.67%. These are descriptive, not statistically significant claims.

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
