<div align="center">

# RECIQ
 
**Schema-Constrained OCR-Free Invoice Intelligence for Tanglish Commercial Documents**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-PEFT%2FLoRA-yellow)
![Model](https://img.shields.io/badge/Backbone-Qwen2--VL--7B--Instruct-orange)
![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red)

Research repository accompanying the RECIQ project.

</div>

---

RECIQ (**Re**ceipt / **In**voice **C**onstrained **IQ**) extracts structured JSON directly from Tamil Nadu commercial invoice images — including Tanglish (Tamil commercial vocabulary in Latin transliteration) — without an OCR preprocessing step.

## Table of Contents

- [Why this is hard](#why-this-is-hard)
- [Architecture](#architecture)
- [Features](#features)
- [Example extraction](#example-extraction)
- [Performance highlights](#performance-highlights)
- [Why RECIQ works](#why-reciq-works)
- [Results](#results)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Method](#method)
- [Dataset](#dataset)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

---

## Task Complexity

- **Tanglish vocabulary** — terms like *Idly*, *Dosai*, *Avarakkai*, *Saree*, *Panneer* are Tamil words in Latin script that generic vision-language models have no prior exposure to.
- **Extreme schema sparsity** — the canonical schema has 174 fields, but a typical invoice populates only 10.6 of them (mean sparsity: 93.9%). Unconstrained generative models either truncate before finishing the JSON or hallucinate values for fields that should be null.

## Architecture

![RECIQ system architecture](docs/images/architecture.png)

*Figure 1 from the paper: invoice image → Qwen2-VL encoder → 174-schema-token-augmented decoder → grammar-constrained beam search → structured JSON → GNN anomaly detection / confidence head.*

## Features

- OCR-free — operates directly on invoice images
- Tanglish-aware — trained on invoices where 99.8% contain at least one Tanglish term
- 174-field sparse schema handling
- Grammar-constrained decoding — syntactically valid JSON in 99% of outputs, with a lightweight repair pass for the rest
- Parameter-efficient LoRA fine-tuning (~1.12B / 7B trainable)
- Per-field confidence scoring for abstention control
- Downstream GNN anomaly detection on extracted invoice graphs

## Example extraction

![Sample Tanglish restaurant invoice](docs/images/sample_invoice.png)

```json
{
  "merchant_name": "Saravana Bhavan",
  "date": null,
  "bill_number": null,
  "gstin": "33AAICS9876X1Z9",
  "sub_total": 1050.0,
  "grand_total": 1157.62,
  "line_items": [
    { "item_name": "Cheese Dosa", "quantity": 2, "price": 120.0, "amount": 240.0 },
    { "item_name": "Chicken Tikka Masala", "quantity": 1, "price": 350.0, "amount": 350.0 },
    { "item_name": "Kozhi Varuval", "quantity": 1, "price": 280.0, "amount": 280.0 },
    { "item_name": "Aamai Vadai", "quantity": 3, "price": 40.0, "amount": 120.0 },
    { "item_name": "Filter Coffee", "quantity": 1, "price": 60.0, "amount": 60.0 }
  ]
}
```

*`merchant_name`, `gstin`, `sub_total`, and `grand_total` are read directly off the receipt (line items sum to 1050.0, matching Sub Total). `date` and `bill_number` are correctly `null` — this particular receipt doesn't print either, and RECIQ's schema design nulls any of the 174 fields absent from the source image rather than hallucinating a value. Abridged for readability — the full 174-field schema also captures the service charge and CGST/SGST breakdown shown on this receipt.*

## Performance highlights

*200-image held-out test set. Full breakdown in [Results](#results) below.*

| Active EM | ParseRate | Line-Item Recall | GNN Macro F1 |
|:---:|:---:|:---:|:---:|
| **83.04%** | **99.0%** | **99.87%** | **70.0%** |

## Why RECIQ works

The paper's ablation study (Table 6) isolates each component's contribution:

- **Qwen2-VL backbone + standard LoRA fine-tuning alone** (no tokenizer surgery, no constrained decoding — "Row A") reaches **81.05% Active EM**, already ~73 points above the fine-tuned Florence-2 baseline (~8.1%).
- **Adding tokenizer surgery + grammar-constrained beam search + repair** ("Row E," full RECIQ) lifts this to **83.04%** — a further **+1.99pp** on top of Row A.

So the majority of RECIQ's advantage over the Florence-2 baseline comes from fine-tuning a stronger multilingual backbone; tokenizer surgery and constrained decoding contribute a smaller additional gain on top of that. Their real value is structural, not just accuracy: they're what make reliable, complete JSON generation possible across a 174-field sparse schema in the first place — moving ParseRate from a system that occasionally produces valid output to one that hits 99%, with only 1% requiring a repair pass.

---

## Results

**Main comparison** (200-image test set; fine-tuned baselines trained on the same 6,924-image split)

| Model | ParseRate | Active EM | LI-Recall | Notes |
|---|---|---|---|---|
| OCR + Regex (EasyOCR) | 100% | 18.07%† | 0% | Relaxed partial-match; strict EM = 0% |
| Donut-base (fine-tuned) | 99% | 0.00% | 0% | Valid JSON structure, semantically empty |
| Qwen2-VL (zero-shot) | 92.5% | 0.00% | 0% | Backbone without fine-tuning |
| Florence-2-base (fine-tuned) | 97% | ~8.1%‡ | 16.67% | Per-domain exact-match; range 7.03–10.09% |
| **RECIQ (ours)** | **99.0%** | **83.04% ± 1.8%** | **99.87%** | 198/200 valid JSON; 878/879 items; 2/200 needed repair |

† Relaxed partial-match protocol; not directly comparable to RECIQ's strict per-field Active EM.
‡ Per-domain exact-match average across 9 domains. RECIQ's 95% CI is from paired bootstrap resampling (1,000 resamples).

Full per-domain breakdown, the complete ablation study, GNN anomaly detection results, and confidence-head calibration curves are in the paper — see [Citation](#citation).

---

## Quick Start

```bash
git clone https://github.com/reciq/RECIQ-bill-intelligence.git
cd RECIQ-bill-intelligence
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen2-VL-7B-Instruct
```

```python
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda"
)
model = PeftModel.from_pretrained(base_model, "lora_adapter/")
model.eval()

# Use the RECIQ tokenizer, not the base Qwen tokenizer —
# the base tokenizer does not recognise the 174 injected schema tokens.
processor = AutoProcessor.from_pretrained("tokenizer/")
```

Full inference example in [Inference](#inference) below.

---

## Repository Structure

```
RECIQ/
│
├── README.md
├── LICENSE
├── requirements.txt
│
├── schema/          # 174-field canonical schema + injected token list
├── tokenizer/        # Qwen2-VL tokenizer extended with 174 schema tokens
├── lora_adapter/      # LoRA adapter config (weights hosted separately — see Model Weights)
├── inference/        # FastAPI inference server (beam search + repair pass)
├── evaluation/        # Scripts reproducing every reported metric
├── configs/          # Training script
├── sample_eval_set/     # Public 200-sample evaluation subset + results
└── paper_data/        # Result JSONs and figures supporting the paper's tables
```

---

## Method

**Tokenizer surgery** — All 174 schema field names are injected as atomic vocabulary tokens (`tokenizer.add_tokens`), replacing multi-token subword fragmentation with single, trainable embeddings. `embed_tokens` and `lm_head` are resized and unfrozen to propagate gradient signal to the new tokens.

**LoRA fine-tuning** — Rank 16, alpha 32, applied to Q/K/V/O projections across all 28 decoder layers, plus the unfrozen embedding and output layers (~1.12B / 7B trainable parameters). Converges in 1,299 steps (3 epochs) to a final training loss of 0.0126.

**Constrained decoding** — A JSON grammar automaton masks invalid tokens at every beam-search step (B=4), producing syntactically valid JSON in 99% of test outputs. A targeted, format-only repair pass (bracket balancing, whitespace/date normalization — no semantic changes) handles the remaining 1%.

**Confidence head** — A single linear layer (3584→1, sigmoid) trained on decoder hidden states to predict whether a field is populated, enabling selectable-threshold abstention (AUC-ROC 0.9912).

**GNN anomaly detection** — Extracted JSON is converted into a directed attributed graph (line items, totals, tax relationships as edges); a 2-layer GraphSAGE model classifies financial irregularities, with GNNExplainer providing per-node attribution for audit review. This is a downstream demonstration of RECIQ's structured output, not a primary contribution.

---

## Dataset

| Property | Value |
|---|---|
| Total instances | 7,124 |
| Vendor domains | 9 |
| Train / Test split | 6,924 / 200 (stratified by domain, seed=42) |
| Schema fields | 174 |
| Mean active fields per sample | 10.6 of 174 (6.1%) |
| Mean sparsity | 93.9% |
| Generation model | Gemini-1.5-flash |
| Anomaly injection rate | 15% of instances |
| Tanglish prevalence | 99.8% (7,110 / 7,124) |

**Domains:** Grocery Supermarket (925) · Restaurants (868) · Textiles & Apparel (813) · Electronics (778) · Pharmacy (775) · Sweets & Snacks (760) · Fruit & Vegetable (739) · Fuel (733) · Movie/Café (733)

**Construction pipeline:**
1. Domain-specific scaffold (schema template + regional merchant profile + Tanglish item vocabulary) assembled per instance.
2. Gemini-1.5-flash generates a candidate JSON invoice; malformed responses are discarded.
3. Programmatic financial-consistency check (line-item totals, tax entries, sub-total, grand total).
4. Anomaly injection (p=0.15): tax mismatch (perturbation factors {0.5, 0.7, 1.3, 1.5}) or a suspicious unmarked line item (e.g. "Misc. Service Fee"). Grand total is recalculated so the anomaly is internally consistent, not just a surface artifact.
5. Receipt-style rendering with camera-capture augmentations: perspective warp, Gaussian blur, background texture blending.

The dataset is generated using the Gemini API; redistribution of the released evaluation subset follows the applicable API terms.

Full dataset release is planned separately. This repository includes a per-domain evaluation subset (`sample_eval_set/`) for reproducibility.

---

## Training

```bash
python configs/03_train.py \
  --model_path /path/to/Qwen2-VL-7B-Instruct \
  --data_path /path/to/train_split.json \
  --output_dir ./output
```

| Parameter | Value |
|---|---|
| Base model | Qwen2-VL-7B-Instruct |
| Schema tokens injected | 174 |
| LoRA rank / alpha | 16 / 32 |
| Target modules | Q, K, V, O (all 28 decoder layers) + `embed_tokens`, `lm_head` |
| Trainable params | ~1.12B / 7B total |
| Learning rate | 2e-4 (cosine schedule, warmup) |
| Effective batch size | 16 (per-device 1 × grad-accum 16) |
| Training steps | 1,299 (3 epochs) |
| Final train loss | 0.0126 |
| Beam size (inference) | 4 |
| Precision | bfloat16 |
| Hardware | 1× NVIDIA H100 80GB PCIe |

---

## Inference

```python
from PIL import Image

image = Image.open("sample_eval_set/images/restaurants_0880.png").convert("RGB")

messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": "Extract all billing details into a structured JSON."}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")

with torch.no_grad():
    output = model.generate(
        **inputs, max_new_tokens=1024, num_beams=4,
        do_sample=False, early_stopping=True
    )

raw = processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=False)[0]
result = raw.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
print(result)
```

For production use, run the included FastAPI server (handles beam search + repair pass):

```bash
CUDA_VISIBLE_DEVICES=0 uvicorn inference.phase6_server:app --host 0.0.0.0 --port 8000
```

---

## Evaluation

```bash
# Active EM, ParseRate, LI-Recall
python evaluation/05_evaluate.py --results sample_eval_set/phase6_eval_results.json

# Ablation Row A (vanilla LoRA, no tokenizer surgery)
python evaluation/eval_row_a.py

# Baseline comparisons
python evaluation/04_eval_baseline.py

# GNN anomaly detection
python evaluation/04_evaluate_gnn.py

# Confidence head — AUC, Precision@Confidence
python evaluation/03_eval_confidence.py
```

---

## Limitations

- **Synthetic data only.** RECIQ is trained and evaluated on synthetically rendered invoice images with camera-capture augmentations (perspective warp, blur, background blending), not photographs of real invoices. Real-world scans may introduce variability (physical creases, ink fade, handwriting) not fully captured by the synthetic pipeline.
- **Small held-out test set.** 200 test images across 9 domains means some domains have as few as 9–11 samples; per-domain numbers should be read with that in mind.
- **Ablation is incomplete.** A no-surgery + beam-search configuration ("Row C") could not be evaluated because the corresponding checkpoint was not retained during training, so beam search's contribution cannot currently be cleanly isolated from tokenizer surgery's.
- **Visual encoder ceiling.** Manual error analysis on the test set attributes about 8–10% of extraction errors to visual-encoding failures on degraded or heavily distorted receipt images — text the encoder misreads regardless of how well-formed the resulting JSON is. This is a limitation of the current visual encoder, not the extraction pipeline itself.
- **Syntax, not semantics, is guaranteed.** Constrained decoding guarantees the output is parseable JSON; it does not guarantee every field value is correct. Semantic accuracy is what Active EM measures.
- **Single language/region.** Currently scoped to Tamil Nadu commercial invoices in Tanglish; cross-lingual transfer to other Indian regional vocabularies is untested.

---

## Citation

```bibtex
@misc{reciq2026,
  title  = {Schema-Constrained Multimodal Extraction for {Tanglish} Invoices
            via Tokenizer Surgery and Constrained Decoding},
  author = {Kruthikha Vishali K and Harishni A and R. Kanniga Devi},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

---

## Acknowledgement

The authors thank Vellore Institute of Technology, Chennai, for providing access to the computational infrastructure used in this work.

## License

**All Rights Reserved.** This repository is made available for review in connection with the accompanying manuscript. No reuse, redistribution, or modification of the code, weights, or data is permitted without prior written permission from the authors. See [LICENSE](LICENSE) for full terms, including separate third-party notices for Qwen2-VL-7B-Instruct (Apache 2.0) and the Gemini-generated dataset.
