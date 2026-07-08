"""
Phase 10 Step 3 — Evaluate RECIQ with confidence filtering.
For each threshold tau, shows Precision and Coverage.
Generates Table T5 + Fig 9 data.
Runtime: ~45 min on GPU (same as normal RECIQ eval).
"""
import os, json, torch, re
import numpy as np
import torch.nn as nn
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

BASE        = "/data/RECIQ_Bill_Intelligence"
MODEL_PATH  = os.path.join(BASE, "phase5/merged_model")
CONF_CKPT   = os.path.join(BASE, "phase10/checkpoints/confidence_head.pt")
TEST_SPLIT  = os.path.join(BASE, "phase2/splits/test.json")
OUT_DIR     = os.path.join(BASE, "phase10/results")
os.makedirs(OUT_DIR, exist_ok=True)

SKIP_KEYS  = {"text", "anomaly_details", "line_items", ""}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

print("="*60)
print("Phase 10 Step 3 — Confidence-Calibrated Evaluation")
print("="*60)


class ConfidenceHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear  = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x)).squeeze(-1)


def normalize(v):
    if v is None: return None
    s = re.sub(r'[₹$,\s]', '', str(v).lower().strip())
    try:    return str(round(float(s), 2))
    except: return s


# Load confidence head
print("Loading confidence head...")
ckpt   = torch.load(CONF_CKPT, weights_only=True)
h_size = ckpt["hidden_size"]
head   = ConfidenceHead(h_size)
head.load_state_dict(ckpt["state_dict"])
head.eval()
print(f"Confidence head loaded. Hidden size: {h_size}, AUC: {ckpt['auc']:.4f}")

# Load RECIQ model
print("Loading RECIQ model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model     = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="cuda"
)
model.eval()

field_token_ids = {
    processor.tokenizer.convert_tokens_to_ids(t): t
    for t in processor.tokenizer.additional_special_tokens
    if not t.startswith('<|')
}
print(f"Schema tokens: {len(field_token_ids)}")

with open(TEST_SPLIT) as f:
    test_samples = json.load(f)

all_field_results = []

print(f"\nRunning inference on 200 test samples...\n")

for idx, sample in enumerate(test_samples[:200]):
    try:
        image = Image.open(sample["image"]).convert("RGB")
        with open(sample["json"]) as f:
            gt = json.load(f)

        content = [
            {"type": "image"},
            {"type": "text",
             "text": "Extract all billing details into a structured JSON."}
        ]
        msgs   = [{"role": "user", "content": content}]
        text   = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text], images=[image],
            padding=True, return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                num_beams=1,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )

        # Decode prediction JSON
        gen_ids    = out.sequences[0, inputs.input_ids.shape[1]:]
        hs_steps   = out.hidden_states
        raw        = processor.batch_decode(
            out.sequences[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=False
        )[0]
        raw_clean  = re.sub(r'<\|[^|]+\|>', '', raw).strip()
        jm         = re.search(r'\{.*\}', raw_clean, re.DOTALL)
        try:
            pred_json = json.loads(jm.group(0)) if jm else {}
        except Exception:
            pred_json = {}

        # Per-field confidence + correctness
        for pos, tid in enumerate(gen_ids.tolist()):
            if int(tid) not in field_token_ids: continue
            fname = field_token_ids[int(tid)]
            if fname in SKIP_KEYS: continue
            if pos >= len(hs_steps): continue

            h    = hs_steps[pos][-1][0, 0, :].float().cpu()
            with torch.no_grad():
                conf = head(h.unsqueeze(0)).item()

            gt_val  = gt.get(fname)
            gt_pop  = (gt_val is not None and
                       str(gt_val).strip() not in ('', 'null', 'None'))
            pred_val = pred_json.get(fname)
            correct  = (normalize(pred_val) == normalize(gt_val)
                        if gt_pop else (pred_val is None))

            all_field_results.append({
                "field":      fname,
                "confidence": float(conf),
                "gt_pop":     int(gt_pop),
                "correct":    int(correct),
                "sample_idx": idx,
            })

        if (idx+1) % 25 == 0:
            print(f"  [{idx+1}/200] field predictions: {len(all_field_results)}")

    except Exception as e:
        if idx < 5:
            print(f"  Error {idx}: {type(e).__name__}: {str(e)[:80]}")
        continue

print(f"\nTotal field predictions: {len(all_field_results)}")

# Precision@Confidence table
print("\n" + "="*55)
print("TABLE T5 — Precision@Confidence (RECIQ + Conf. Head)")
print("="*55)
print(f"{'τ':>5} {'Precision':>10} {'Coverage':>10} "
      f"{'N_conf':>8} {'Abstained':>10}")
print("-"*45)

table_rows = []
total = len(all_field_results)

for tau in THRESHOLDS:
    conf_mask = [r for r in all_field_results if r["confidence"] >= tau]
    n_conf    = len(conf_mask)
    abstained = total - n_conf
    coverage  = n_conf / max(total, 1)

    if n_conf > 0:
        # Among confident + populated fields, how many are correct?
        pop_conf  = [r for r in conf_mask if r["gt_pop"] == 1]
        precision = (sum(r["correct"] for r in pop_conf) /
                     max(len(pop_conf), 1))
    else:
        precision = 0.0

    print(f"{tau:>5.1f} {precision:>10.3f} {coverage:>10.3f} "
          f"{n_conf:>8} {abstained:>10}")
    table_rows.append({
        "threshold": tau,
        "precision": round(precision, 4),
        "coverage":  round(coverage, 4),
        "n_confident": n_conf,
        "abstained": abstained,
    })

# Baseline: RECIQ without confidence filtering (tau=0)
base_pop  = [r for r in all_field_results if r["gt_pop"] == 1]
base_prec = sum(r["correct"] for r in base_pop) / max(len(base_pop), 1)
print(f"\nBaseline (no filtering): precision={base_prec:.3f}, "
      f"coverage=1.000")

results = {
    "table_t5":             table_rows,
    "baseline_precision":   round(base_prec, 4),
    "total_fields":         total,
    "n_test_samples":       200,
    "confidence_head_auc":  float(ckpt["auc"]),
}
with open(os.path.join(OUT_DIR, "confidence_results.json"), "w") as f:
    json.dump(results, f, indent=2)

fig9 = {
    "thresholds": [r["threshold"] for r in table_rows],
    "precisions": [r["precision"] for r in table_rows],
    "coverages":  [r["coverage"]  for r in table_rows],
    "baseline_precision": round(base_prec, 4),
}
with open(os.path.join(OUT_DIR, "fig9_data.json"), "w") as f:
    json.dump(fig9, f, indent=2)

print(f"\nSaved → {OUT_DIR}/confidence_results.json")
print(f"Saved → {OUT_DIR}/fig9_data.json")
print("Done. Run 04_export_results.py next.")
