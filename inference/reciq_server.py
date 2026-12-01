"""
RECIQ inference server: beam search (B = 4) + rule-based repair.

This is the decoding set-up described in the paper (Section 4.5):
  1. The fine-tuned, schema-augmented Qwen2-VL model scores next tokens.
  2. Standard beam search with B = 4 (no sampling). No grammar mask is applied.
  3. If the output does not parse as JSON, a deterministic rule-based repair
     pass is applied once, and the output is parsed again.

Behaviour is the same as the server used for the paper's evaluation; only the
unused grammar-library import was removed.

Run:
  RECIQ_MODEL_PATH=/path/to/merged_model python inference/reciq_server.py
"""

import base64, io, os, json, time, re
from typing import List, Optional, Any

import torch
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_PATH = os.environ.get("RECIQ_MODEL_PATH", "./merged_model")
REPAIR_LOG = os.environ.get("RECIQ_REPAIR_LOG", "./repair_log.csv")
NUM_BEAMS = 4
STAGE3_LOG = []

print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="cuda"
)
model.eval()
print("Model loaded.")

app = FastAPI()


# ---------------------------------------------------------------- repair
def format_repair(text, sample_id="unknown"):
    """Rule-based repair. Returns (text, was_repaired, repair_types).

    Rules: curly quotes -> straight quotes; surrounding whitespace trimmed;
    letter O / l between two digits -> 0 / 1; commas inside numbers removed
    (e.g. 1,00,000 -> 100000); missing closing } and ] appended.
    It never adds values for absent fields.
    """
    original, repairs = text, []

    cleaned = re.sub(r"[“”‘’]", '"', text)
    if cleaned != text:
        repairs.append("quote_norm"); text = cleaned

    cleaned = text.strip()
    if cleaned != text:
        repairs.append("whitespace"); text = cleaned

    cleaned = re.sub(r"(?<=[0-9])O(?=[0-9])|(?<=[0-9])l(?=[0-9])",
                     lambda m: "0" if m.group() == "O" else "1", text)
    if cleaned != text:
        repairs.append("ocr_artifact"); text = cleaned

    cleaned = re.sub(r"\d[\d,]+\d", lambda m: m.group(0).replace(",", ""), text)
    if cleaned != text:
        repairs.append("numeric_norm"); text = cleaned

    open_braces = text.count("{") - text.count("}")
    open_brackets = text.count("[") - text.count("]")
    if open_braces > 0:
        text += "}" * open_braces; repairs.append("bracket_balance")
    if open_brackets > 0:
        text += "]" * open_brackets; repairs.append("bracket_balance")

    if repairs:
        STAGE3_LOG.append({"sample_id": sample_id, "repair_types": repairs,
                           "pre_repair": original[:200], "post_repair": text[:200]})
    return text, bool(repairs), repairs


def parse_or_repair(text, sample_id="unknown"):
    try:
        return json.loads(text), False, []
    except json.JSONDecodeError:
        pass
    repaired, was_repaired, types = format_repair(text, sample_id)
    try:
        return json.loads(repaired), was_repaired, types
    except json.JSONDecodeError:
        return None, was_repaired, types + ["parse_failed"]


# ---------------------------------------------------------------- API
class Message(BaseModel):
    role: str
    content: Any


class ChatRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 2048


def extract_images(messages):
    images = []
    for msg in messages:
        if isinstance(msg.content, list):
            for item in msg.content:
                if isinstance(item, dict) and item.get("type") == "image_url":
                    url = item["image_url"]["url"]
                    if url.startswith("data:image"):
                        b64 = url.split(",", 1)[1]
                        images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
    return images


PROMPT = ("Extract all billing details from this receipt into a structured JSON. "
          "Output ONLY a valid JSON object with the invoice fields. "
          "Start your response with { and end with }.")


@app.get("/v1/models")
def list_models():
    return {"data": [{"id": "reciq-model"}]}


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    t_start = time.time()
    images = extract_images(req.messages)
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": PROMPT}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images or None, padding=True,
                       return_tensors="pt").to("cuda")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=req.max_tokens,
                             num_beams=NUM_BEAMS, early_stopping=True, do_sample=False)

    raw = processor.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                 skip_special_tokens=False)[0]
    raw = raw.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        raw = m.group(0)

    parsed, was_repaired, repair_types = parse_or_repair(raw, f"req_{int(t_start)}")
    result = json.dumps(parsed, ensure_ascii=False, indent=2) if parsed is not None else raw
    return {
        "choices": [{"message": {"role": "assistant", "content": result}}],
        "usage": {"repair_applied": was_repaired, "repair_types": repair_types,
                  "latency_s": round(time.time() - t_start, 3)},
    }


@app.get("/repair_log")
def get_repair_log():
    return {"total_repairs": len(STAGE3_LOG), "log": STAGE3_LOG}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
