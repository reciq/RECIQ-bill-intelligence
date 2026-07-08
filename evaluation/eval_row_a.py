"""
Evaluate Row A model on 200 test samples.
Outputs ParseRate, ActiveEM, LI-Recall for Table T3 Row A.
"""
import json, os, re, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

BASE       = "/data/RECIQ_Bill_Intelligence"
MODEL_PATH = os.path.join(BASE, "phase8_ablation/merged_model_row_a")
TEST_SPLIT = os.path.join(BASE, "phase2/splits/test.json")
OUT_FILE   = os.path.join(BASE, "phase8_ablation/row_a_results.json")

SKIP_KEYS = {"text", "anomaly_details", "line_items", ""}

with open(TEST_SPLIT) as f:
    test_samples = json.load(f)

def normalize(v):
    if v is None: return None
    s = str(v).lower().strip()
    s = re.sub(r'[₹$,\s]', '', s)
    try: return str(round(float(s), 2))
    except: return s

print("Loading Row A model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="cuda"
)
model.eval()
print("Model loaded")

parse_ok  = 0
em_scores = []
li_scores = []

for i, sample in enumerate(test_samples[:200]):
    try:
        image = Image.open(sample["image"]).convert("RGB")
        with open(sample["json"]) as f:
            gt = json.load(f)

        content = [{"type": "image"},
                   {"type": "text",
                    "text": "Extract all billing details into a structured JSON."}]
        msgs = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(msgs, tokenize=False,
                                              add_generation_prompt=True)
        inputs = processor(text=[text], images=[image],
                           padding=True, return_tensors="pt").to("cuda")

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=2048,
                                  do_sample=False, num_beams=4,
                                  early_stopping=True)

        trimmed = out[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(trimmed, skip_special_tokens=False)[0]
        raw = raw.replace("<|im_end|>","").replace("<|im_start|>","").strip()

        jm = re.search(r'\{.*\}', raw, re.DOTALL)
        if jm: raw = jm.group(0)

        try:
            pred = json.loads(raw)
            parse_ok += 1
        except:
            pred = {}

        active = {k: v for k, v in gt.items()
                  if k not in SKIP_KEYS and v is not None
                  and str(v).strip() not in ('', 'null', 'None')}
        if active:
            hits = sum(1 for k, v in active.items()
                       if normalize(pred.get(k)) == normalize(v))
            em_scores.append(hits / len(active))

        gt_items   = gt.get("line_items") or []
        pred_items = pred.get("line_items") or [] if isinstance(pred, dict) else []
        if gt_items:
            matched = sum(1 for g in gt_items for p in pred_items
                          if str(g.get("item_name","")).lower() ==
                             str(p.get("item_name","")).lower())
            li_scores.append(min(matched, len(gt_items)) / len(gt_items))

    except Exception as e:
        print(f"  Error sample {i}: {e}")

    if (i+1) % 20 == 0:
        em = sum(em_scores)/len(em_scores) if em_scores else 0
        print(f"[{i+1}/200] ParseRate={parse_ok}/{i+1} ActiveEM={em:.3f}")

n = 200
em  = sum(em_scores)/len(em_scores) if em_scores else 0
li  = sum(li_scores)/len(li_scores) if li_scores else 0

print("\n" + "="*50)
print("ROW A RESULTS (Table T3)")
print("="*50)
print(f"ParseRate: {parse_ok}/{n} ({100*parse_ok/n:.1f}%)")
print(f"ActiveEM:  {em:.4f} ({100*em:.2f}%)")
print(f"LI-Recall: {li:.4f} ({100*li:.2f}%)")
print(f"\nΔEM vs Full RECIQ (83.04%): {100*em - 83.04:+.2f}%")
print("(negative ΔEM = surgery helps this much)")

results = {
    "row": "A",
    "description": "Vanilla LoRA, no tokenizer surgery, no constrained decoding",
    "parse_rate": round(parse_ok/n, 4),
    "active_em":  round(em, 4),
    "li_recall":  round(li, 4),
    "delta_em_vs_full_reciq": round(em - 0.8304, 4),
}
with open(OUT_FILE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUT_FILE}")
