import os, json, re, torch, random
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, AutoTokenizer
from peft import PeftModel
from qwen_vl_utils import process_vision_info

BASE = "/data/RECIQ_Bill_Intelligence"
INIT_MODEL = f"{BASE}/phase3/init_model"
ADAPTER_PATH = f"{BASE}/phase3/checkpoints/final_adapter"
TEST_SPLIT = f"{BASE}/phase2/splits/test.json"

with open(f"{BASE}/phase1/model_config.json") as f: 
    BASE_MODEL_NAME = json.load(f)["base_model"]

print("⏳ Loading Base Model...")
base_model = Qwen2VLForConditionalGeneration.from_pretrained(INIT_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

processor = AutoProcessor.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
processor.tokenizer = AutoTokenizer.from_pretrained(INIT_MODEL, trust_remote_code=True)

def restore_keys_and_parse(raw_text):
    s = raw_text.replace("\n", " ").strip()
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start:end+1]
    s = re.sub(r'"?<\|([^|>]+)\|>"?', r'"\1"', s)
    s = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(s), True
    except Exception:
        return {}, False

print(f"📂 Loading Test Data from {TEST_SPLIT}")
with open(TEST_SPLIT) as f:
    test_data = json.load(f)

total_fields = 0
matched_fields = 0
parse_successes = 0

print(f"🚀 Starting Inference on {len(test_data)} samples...")
for item in tqdm(test_data):
    with open(item["json"]) as jf:
        gold_json = json.load(jf)
        
    messages = [{"role": "user", "content": [{"type": "image", "image": item["image"]}, {"type": "text", "text": "Extract invoice fields to JSON."}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False, temperature=0.0, eos_token_id=processor.tokenizer.eos_token_id)
        
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    raw_output = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
    
    pred_json, parsed_successfully = restore_keys_and_parse(raw_output)
    
    if parsed_successfully:
        parse_successes += 1
        
    # Field-level comparison
    for key, gold_val in gold_json.items():
        total_fields += 1
        if pred_json.get(key) == gold_val:
            matched_fields += 1

print("\n" + "="*50)
print("📊 FINAL FIELD-LEVEL VALIDATION REPORT")
print("="*50)
print(f"Total Invoices Tested: {len(test_data)}")
print(f"Valid JSON Parsed:     {parse_successes}/{len(test_data)} ({(parse_successes/len(test_data))*100:.1f}%)")
print(f"Total Fields Checked:  {total_fields}")
print(f"Total Fields Matched:  {matched_fields}")
print(f"Field-Level Accuracy:  {(matched_fields/total_fields)*100:.2f}%")
print("="*50)
