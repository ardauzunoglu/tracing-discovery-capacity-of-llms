# Tracing the Scientific Discovery Capacity of LLMs to Their Training Data

[![arXiv](https://img.shields.io/badge/arXiv-2611.03617-b31b1b.svg)](https://arxiv.org/abs/2611.03617)

Code for our paper *Tracing the Scientific Discovery Capacity of LLMs to Their Training Data*.
We argue that **monofacts** (facts seen once during training) set an LLM's
discovery capacity, and test this by varying the monofact rate of the training data in
two domains:

- **Materials science:** propose a material from desired properties.
- **Regulatory genomics:** propose a DNA sequence edit for an MPRA design request.

## Setup

```bash
pip install -r requirements.txt
```

Training and vLLM evaluation need CUDA GPUs. Distillation and API evaluation also need
`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`.

Download the datasets from the Hugging Face Hub into `data/` (needs the `hf` CLI from
`huggingface-hub`):

```bash
./download_data.sh    # both domains, or pass materials_science / regulatory_genomics
```

| Domain | Dataset |
|---|---|
| Materials science | [`ardauzunoglu/materials-discovery`](https://huggingface.co/datasets/ardauzunoglu/materials-discovery) |
| Regulatory genomics | [`ardauzunoglu/regulatory-genomics`](https://huggingface.co/datasets/ardauzunoglu/regulatory-genomics) |

## Pipeline

Each step has a launcher per domain. Default variables
(model, data and output paths) can be overridden with environment variables.

### 1. Distillation (optional)

The released stage-2 data already includes the reasoning traces. To regenerate them, a teacher model writes a trace that leads to each known answer:

```bash
INPUT=path/to/stage1_examples.parquet bash distillation/materials_science/generate_cif.sh
INPUT=path/to/stage1_examples.parquet bash distillation/regulatory_genomics/generate.sh
```

Runs can be resumed. `distillation/calculate_jsonl_cost.py` reports the token cost of a finished run.

### 2. Training

LoRA SFT runs once for each `ratio_*/variant_*` split. Stage 1 trains on answers (i.e., material or DNA edit itself) only.
Stage 2 continues from each merged stage-1 model and trains on reasoning traces at the same monofact rate.

```bash
bash train/materials_science/stage1/train.sh
bash train/materials_science/stage1/merge.sh   # merge the LoRA adapters into full models
bash train/materials_science/stage2/train.sh
bash train/materials_science/stage2/merge.sh
```

`RATIO_FILTER`, `VARIANT_FILTER` and `RATIO_ORDER` limit or reorder a sweep. 

### 3. Evaluation

```bash
# one model (set MODEL to evaluate another)
bash evaluation/materials_science/evaluate_matsci_vllm.sh

# every merged checkpoint in a sweep (--mode candidate-only for stage 1)
bash evaluation/materials_science/evaluate_matsci_vllm_models.sh --mode cot --k 16
```

Runs resume if interrupted, and only the final structured answer is scored. API models
are evaluated with `evaluate_matsci_api.py` / `evaluate_matsci_api_cif.py`, and
`rescore_matsci_evaluations.sh` recomputes metrics from saved generations.

## Citation

```bibtex
@article{uzunoglu2026tracing,
  title   = {Tracing the Scientific Discovery Capacity of LLMs to Their Training Data},
  author  = {Uzunoglu, Arda and Revsine, Mahler and Schatz, Michael and Van Durme, Benjamin
             and Farajtabar, Mehrdad and Khashabi, Daniel and Nalisnick, Eric},
  journal = {arXiv preprint arXiv:2611.03617},
  year    = {2026}
}
```
