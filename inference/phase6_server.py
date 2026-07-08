import base64, io, os, uvicorn
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Any
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "/data/RECIQ_Bill_Intelligence/phase5/merged_model"
print("Loading model...")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="cuda"
)
model.eval()
print("Model loaded!")

app = FastAPI()

class Message(BaseModel):
    role: str
    content: Any

class ChatRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 2048

def extract_image_and_text(messages):
    pil_images = []
    text_prompt = ""
    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            text_prompt += content
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text_prompt += item.get("text", "")
                    elif item.get("type") == "image_url":
                        url = item["image_url"]["url"]
                        if url.startswith("data:image"):
                            b64 = url.split(",", 1)[1]
                            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                            pil_images.append(img)
    return pil_images, text_prompt

@app.get("/v1/models")
def list_models():
    return {"data": [{"id": "reciq-model"}]}

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    pil_images, text_prompt = extract_image_and_text(req.messages)

    # Build Qwen2-VL message format
    content = []
    for _ in pil_images:
        content.append({"type": "image"})
    content.append({"type": "text", "text": text_prompt})
    qwen_messages = [{"role": "user", "content": content}]

    text = processor.apply_chat_template(
        qwen_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=pil_images if pil_images else None,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=req.max_tokens)
    trimmed = out[:, inputs.input_ids.shape[1]:]
    result = processor.batch_decode(trimmed, skip_special_tokens=False)[0]
    result = result.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
    return {"choices": [{"message": {"role": "assistant", "content": result}}]}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
