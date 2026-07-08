import json, re, os
from deepdiff import DeepDiff # Optional, but good if installed. We will use simple metrics for safety.

BASE = "/data/RECIQ_Bill_Intelligence"
RESULTS_FILE = f"{BASE}/phase2/zero_shot_results.json"
SCHEMA_FILE = f"{BASE}/phase1/schema.json"

def clean_json(text):
    """Attempts to extract JSON from Markdown or raw text."""
    # 1. Try finding markdown block
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1)
    # 2. Try finding outer brackets
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        return match.group(1)
    return text

def run_eval():
    if not os.path.exists(RESULTS_FILE):
        print("❌ No results file found.")
        return

    with open(RESULTS_FILE) as f:
        results = json.load(f)
        
    with open(SCHEMA_FILE) as f:
        schema_keys = set(json.load(f)["properties"].keys())

    valid_json = 0
    total = len(results)
    field_hits = 0
    field_total = 0

    print(f"📊 Evaluating {total} samples...")

    for res in results:
        raw = res["generated_text"]
        cleaned = clean_json(raw)
        
        try:
            pred = json.loads(cleaned)
            valid_json += 1
            
            # Simple Key Overlap Metric (How many required fields did it find?)
            pred_keys = set(pred.keys())
            overlap = schema_keys.intersection(pred_keys)
            field_hits += len(overlap)
            field_total += len(schema_keys)
            
        except json.JSONDecodeError:
            pass # Invalid JSON

    validity_rate = (valid_json / total) * 100
    field_coverage = (field_hits / field_total) * 100 if field_total > 0 else 0

    print("-" * 40)
    print(f"✅ Syntactic Validity:  {validity_rate:.1f}%")
    print(f"✅ Schema Field Match:  {field_coverage:.1f}%")
    print("-" * 40)
    
    if validity_rate < 50:
        print("📉 Verdict: Model struggles with structure. Phase 3 Training is ESSENTIAL.")
    else:
        print("📈 Verdict: Good baseline. Phase 3 will focus on accuracy and strict schema compliance.")

if __name__ == "__main__":
    run_eval()
