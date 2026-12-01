<div align="center">

# RECIQ

**Receipt/Invoice Constrained IQ: OCR-free extraction of Indian retail invoices into a 174-field JSON schema**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-PEFT%2FLoRA-yellow)
![Model](https://img.shields.io/badge/Backbone-Qwen2--VL--7B--Instruct-orange)
![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red)

Code, schema and evaluation material for the paper
*"Schema-Constrained Multimodal Extraction of Indian Commercial Invoices Under Extreme Schema Sparsity"*,
submitted to *Knowledge-Based Systems*.

Kruthikha Vishali K, Harishni A, R. Kanniga Devi · VIT Chennai

</div>

---

RECIQ reads an image of a receipt-style Indian retail invoice and outputs a JSON record that follows a fixed
174-field schema, without a separate OCR step.

## Method in brief

- **Backbone:** Qwen2-VL-7B-Instruct.
- **Tokenizer surgery:** the 174 schema field names are added to the vocabulary as single tokens
  (`tokenizer/`).
- **Fine-tuning:** LoRA (r = 16, α = 32) on the Q, K, V, O, gate, up and down projections of all 28 decoder
  layers, with `embed_tokens` and `lm_head` trained in full (≈1.12B trainable parameters).
- **Decoding:** standard beam search, B = 4. **No grammar mask is applied during decoding.**
- **Rule-based repair:** applied once, only when the raw output does not parse as JSON. Rules: curly quotes →
  straight quotes, O/l between digits → 0/1, commas inside numbers removed, missing `}` / `]` appended,
  surrounding whitespace trimmed. It never adds values for absent fields.
- **Confidence head:** a linear layer (3584 → 1) on decoder hidden states that predicts whether each field is
  populated.
- **Downstream demo:** the JSON is converted into an invoice graph, and a two-layer GraphSAGE model classifies it
  as Normal or one of five synthetic anomaly types.

## Results (200-image test set)

| Model | Usable output | Active EM | LI-Recall |
|---|---|---|---|
| OCR + Regex (EasyOCR) | 100% | 18.07% (relaxed match; strict 0%) | 0% |
| Donut-base (fine-tuned) | 99% | 0.00% | 0% |
| Qwen2-VL (zero-shot) | 92.5% | 0.00% | 0% |
| Florence-2-base (fine-tuned) | 97% (regex recovery) | 34.43% (all 200) / 34.55% (198) | 16.67% |
| **RECIQ** | **99.0%** | **83.04% ± 1.0** (198 parseable) / 82.21% (all 200) | **99.89%** |

- Active EM is computed per invoice over the fields that are non-null in the ground truth. ± is a 95% bootstrap
  interval (1,000 resamples).
- The two RECIQ parse failures contain an unescaped double quote (an inch mark) inside an item name.
- Without the bill number and date, which are in the ground truth but not printed on most images, Active EM is
  97.26%.

**Ablation (all 200 invoices, failed parses = 0):**

| Row | Configuration | ParseRate | Active EM |
|---|---|---|---|
| A | No surgery, beam B = 4 | 97.0% | 81.05% |
| B | Surgery, greedy | 99.0% | 81.76% |
| C | No surgery, greedy | not run | not run |
| D | Surgery, beam B = 4, no repair | 99.0% | 82.31% |
| E | Full RECIQ (surgery, beam, repair) | 99.0% | 82.21% |

**Confidence head:** AUC-ROC 0.9884, average precision 0.9593.
**GNN anomaly detection:** six-class macro F1 85.9% (85.8 ± 1.2, mean ± SD over four seeds).

## Dataset

- 7,124 synthetic receipt-style invoice images from nine vendor domains (grocery, restaurants, textiles,
  electronics, pharmacy, sweets, fruit/vegetable, fuel, movie/cafe), generated with the Gemini-1.5-flash API and
  rendered with camera-style augmentations.
- Random split (seed 42): 6,924 train / 200 test.
- Mean sparsity 93.9% (10.6 of 174 fields filled per invoice).
- All invoices are normal transactions. The anomalies used in the GNN demo are created separately by perturbing
  invoice graphs.

## Repository layout

| Folder | Contents |
|---|---|
| `schema/` | 174-field schema definition |
| `tokenizer/` | tokenizer configuration with the 174 added tokens |
| `configs/` | training script and configuration |
| `inference/` | inference server (`reciq_server.py`: beam search B = 4 + rule-based repair) |
| `evaluation/` | evaluation scripts |
| `lora_adapter/` | LoRA adapter configuration (weights will be released on acceptance) |
| `sample_eval_set/` | test subset covering all nine domains |
| `paper_data/` | data behind the tables and figures |

## Usage

```bash
git clone https://github.com/reciq/RECIQ-bill-intelligence.git
cd RECIQ-bill-intelligence
pip install torch transformers peft accelerate fastapi uvicorn pillow

# training (Qwen2-VL-7B-Instruct base model required)
python configs/03_train.py

# inference server: beam search B = 4 + rule-based repair
RECIQ_MODEL_PATH=/path/to/merged_model python inference/reciq_server.py

# evaluation
python evaluation/05_evaluate.py          # ParseRate, Active EM, LI-Recall (Table 4)
python evaluation/eval_row_a.py           # ablation Row A
python evaluation/04_eval_baseline.py     # baselines
python evaluation/03_eval_confidence.py   # confidence head
python evaluation/04_evaluate_gnn.py      # GNN anomaly detection
```

## Limitations

- Synthetic data only; training and test images come from the same generator.
- Small test set (10 to 30 invoices per domain).
- Row C of the ablation (no surgery, greedy) was not run.
- Valid JSON is not guaranteed, because decoding is not constrained.
- Bill number and date are in the ground truth but not printed on most images.

## Licence

All Rights Reserved during the review period: no reuse, redistribution or modification of the code, weights or
data without prior written permission from the authors. An open-licence release and a permanent DOI archive will
follow on acceptance. Third-party notices: Qwen2-VL-7B-Instruct (Apache 2.0); the dataset was generated with the
Gemini API and is redistributed in line with its terms of use.
