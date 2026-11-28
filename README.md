# VLM_EncoderDecoder_Florence2

**Florence-2 Base / Large fine-tuned on synthetic VQA - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). VLM repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Architecture

Encoder-decoder: DaViT vision encoder, BART-style text encoder over image + prompt tokens, autoregressive text decoder (transformers 5.22 native `Florence2ForConditionalGeneration`, checkpoints `florence-community/Florence-2-*`).

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**SoC-VQA** (generated, `code/synthworld.py`): 384 x 384 Level-1 scenes, 7 question families with exact answers (count, exist, color, shape - non-relational; left/right, nearest, farthest - relational), one-word answers, exact match after lower-casing. Train: 10,000 scenes x 7 questions sampled on the fly; test: 200 unseen scenes x 7 = 1,400 questions (the first 280 every 100 steps, all 1,400 at the budgets). Training: `code/train_vqa.py`, effective batch 8, AdamW (wd 0), 100 warm-up steps then constant LR (LoRA 2e-4, full 2e-5), grad-norm clip 1.0, 3,000 steps; the 1,000-step budget is the checkpoint of the same run. Generation stops at the end-of-turn token used in training.

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results (SoC-VQA, mean of seeds; range in brackets)

| Model | Fine-tuning | Seeds | Zero-shot (step 0) | Exact match, 1,000 steps | Exact match, 3,000 steps (range) | Relational | Non-relational | Delta (3,000 - zero-shot) | Peak on the 280-question curve (step) | Drop after peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Florence-2 Base | full, fp32 master + bf16 autocast | 3 | 0.007 | 0.756 (0.048) | 0.876 (0.003) | 0.799 | 0.934 | +0.869 | 0.906 (2300) | 0.020 |
| Florence-2 Large | LoRA r=16 (language model), base bf16 | 3 | 0.025 | 0.868 (0.061) | 0.932 (0.024) | 0.884 | 0.968 | +0.907 | 0.942 (1900) | 0.017 |

Exact match per question family at 3,000 steps:

| Model | count | exist | color | shape | leftright | nearest | farthest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Florence-2 Base | 0.870 | 0.998 | 0.937 | 0.930 | 0.947 | 0.718 | 0.733 |
| Florence-2 Large | 0.948 | 1.000 | 0.948 | 0.973 | 0.973 | 0.833 | 0.845 |

**Finding.** Florence-2 Base: zero-shot 0.007 -> 0.876 after 3,000 steps (relational 0.799, non-relational 0.934); Florence-2 Large: zero-shot 0.025 -> 0.932 after 3,000 steps (relational 0.884, non-relational 0.968). Relational questions stay below non-relational ones for every model.

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `florence2_base_v4` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 6.682 | 0.0 |  |
| `florence2_large_v5` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 2.312 | 0.057 |  |

## Weights

Release **v1.0** (6 files, SHA-256 in `SHA256SUMS.txt`): `socvqa_florence2_base_full_3000_s777.safetensors`, `socvqa_florence2_base_full_3000_s778.safetensors`, `socvqa_florence2_base_full_3000_s779.safetensors`, `socvqa_florence2_large_lora_3000_s777.safetensors`, `socvqa_florence2_large_lora_3000_s778.safetensors`, `socvqa_florence2_large_lora_3000_s779.safetensors`. LoRA files hold only the adapter tensors; full fine-tunes hold every parameter (fp32). The base model id, Hub revision and adapter settings are in the safetensors metadata.

```python
from safetensors import safe_open; from safetensors.torch import load_file
f = 'socvqa_florence2_base_full_3000_s777.safetensors'
meta = safe_open(f, 'pt').metadata()          # base_model, revision, mode, lora_* settings
from transformers import AutoModelForImageTextToText; from peft import LoraConfig, get_peft_model
m = AutoModelForImageTextToText.from_pretrained(meta['base_model'], revision=meta['revision'])
if meta['mode'] == 'lora':
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=meta['lora_target_modules']))
sd = load_file(f); params = dict(m.named_parameters())
assert set(sd) <= set(params); [params[k].data.copy_(v) for k, v in sd.items()]
```

**Licence.** Code and documentation of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). The fine-tuned weights follow the base model's licence (`licenses/MODEL_LICENSES.md`).

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_hf.py --name florence2_base --model florence-community/Florence-2-base --mode full
python code/train_vqa.py --name vqa_florence2_base_s777 --model florence-community/Florence-2-base --mode full --seed 777 --steps 3000 --short 1000
```
Exact settings of every run: `results/runs/<run>/run_meta.json`.
