# Agricultural VLM Fine-tuning

Fine-tuning a Vision Language Model to identify crop diseases and pests from field photos.

The base model is **Qwen3.5-4B** trained on the [Agri-CM3](https://huggingface.co/datasets/HIT-Kwoo/Agri-CM3) benchmark — a dataset covering 11 crops, 45 diseases, and 107 pests. The original dataset is in Chinese, so I prepared an English version specifically for VLM fine-tuning: [farukalamai/Agri-CM3-Vision-Unsloth](https://huggingface.co/datasets/farukalamai/Agri-CM3-Vision-Unsloth).

## Dataset Subsets

| Subset | Task |
|---|---|
| `Disease-P` | Identify crop or disease from a photo |
| `Disease-P-M` | Identify + reason about visible symptoms |
| `Disease-P-M-K` | Identify + reason + apply domain knowledge |
| `Pest-P` | Identify pest from a photo |
| `Pest-P-K` | Identify pest + apply domain knowledge |
| `all-image` | All 5 subsets merged (~8,939 samples) |

## How to Run

### Option 1 — Unsloth Studio (no code)

The easiest way. Open [Unsloth Studio](https://unsloth.ai/docs/new/studio), point it at the dataset and hit train.

1. Model: `unsloth/Qwen3.5-4B`
2. Dataset: `farukalamai/Agri-CM3-Vision-Unsloth`
3. Subset: pick any (start with `Disease-P-M-K`)
4. Train Split: `train` / Evaluation Split: `validation`
5. Target Format: `ChatML`

### Option 2 — Notebook (Colab / Kaggle)

Open `agri_cm3_vision_finetune.ipynb` in Google Colab or Kaggle. Both are supported — the install cell detects the environment automatically.

Kaggle gives 30 hours/week free GPU which is more generous than Colab free tier.

Before running, change the subset in the dataset cell if needed:

```python
SUBSET = "Disease-P-M-K"  # or Disease-P, Pest-P, all-image, etc.
```

The notebook covers:
- Loading the model with 4bit quantization
- Converting the dataset to Unsloth's expected format
- Training with LoRA (r=16)
- Running inference before and after training
- Saving the LoRA adapters or exporting to GGUF

## Requirements

No local setup needed if using Colab or Kaggle. If running locally:

```bash
pip install unsloth trl transformers datasets
```

A GPU with at least 16GB VRAM is recommended. The notebook uses 4bit quantization so it fits in a T4 (16GB).

## Results

Trained on `Disease-P` subset, 60 steps, RTX 5070 Ti:
- Loss: 2.988 → 0.29
- VRAM used: 14.5 / 16 GB
- Training time: ~6 minutes
