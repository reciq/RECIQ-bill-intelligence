import os, json, torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset

BASE = "/data/RECIQ_Bill_Intelligence"
INIT_MODEL = f"{BASE}/phase3/init_model"
DATA_FILE = f"{BASE}/phase3/train.jsonl"
OUT_DIR = f"{BASE}/phase3/checkpoints"

with open(f"{BASE}/phase1/model_config.json") as f: MAX_LEN = json.load(f)["max_position_embeddings"]

class QwenDataset(Dataset):
    def __init__(self, data_path, processor):
        self.data = [json.loads(line) for line in open(data_path)]
        self.processor = processor
        self.marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __len__(self): return len(self.data)

    def __getitem__(self, i):
        messages = self.data[i]["messages"]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(messages)
        
        # DEFENSIVE TRUNCATION
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=False, truncation=True, max_length=MAX_LEN, return_tensors="pt"
        )
        
        input_ids = inputs["input_ids"][0]
        labels = input_ids.clone()
        
        # PRECISE LOSS MASKING
        start_idx = -1
        window = len(self.marker)
        input_list = input_ids.tolist()
        for j in range(len(input_list) - window + 1):
            if input_list[j:j+window] == self.marker:
                start_idx = j + window
                break
                
        if start_idx != -1: labels[:start_idx] = -100
        else: labels[:] = -100 
        
        return {
            "input_ids": input_ids,
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values": inputs["pixel_values"][0],
            "image_grid_thw": inputs["image_grid_thw"][0],
            "labels": labels
        }

def train():
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        INIT_MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
    )
    model.gradient_checkpointing_enable() # EXPLICIT CHECKPOINTING
    
    # LORA + EMBEDDING SURGERY
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["embed_tokens", "lm_head"] 
    )
    model = get_peft_model(model, peft_config)
    
    # OBSERVABILITY: Confirm what is being trained
    print("\n" + "="*40)
    model.print_trainable_parameters()
    print("="*40 + "\n")
    
    processor = AutoProcessor.from_pretrained(INIT_MODEL)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
        
    # DYNAMIC PADDING COLLATOR (No None fallbacks)
    def collate_fn(batch):
        input_ids = torch.nn.utils.rnn.pad_sequence([x["input_ids"] for x in batch], batch_first=True, padding_value=processor.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence([x["labels"] for x in batch], batch_first=True, padding_value=-100)
        attention_mask = input_ids.ne(processor.tokenizer.pad_token_id)
        
        pixel_values = torch.cat([x["pixel_values"] for x in batch], dim=0)
        image_grid_thw = torch.cat([x["image_grid_thw"] for x in batch], dim=0)
        
        return {
            "input_ids": input_ids, "labels": labels, "attention_mask": attention_mask,
            "pixel_values": pixel_values, "image_grid_thw": image_grid_thw
        }

    args = TrainingArguments(
        output_dir=OUT_DIR, per_device_train_batch_size=1, gradient_accumulation_steps=16,
        num_train_epochs=3, learning_rate=2e-4, bf16=True, gradient_checkpointing=True,
        logging_steps=10, save_strategy="epoch", save_total_limit=3, report_to="none",
        dataloader_pin_memory=False, remove_unused_columns=False
    )
    
    trainer = Trainer(
        model=model, args=args, train_dataset=QwenDataset(DATA_FILE, processor), data_collator=collate_fn
    )
    
    print("🔥 Starting Training...")
    trainer.train()
    trainer.save_model(f"{OUT_DIR}/final_adapter")
    print("✅ Training Complete.")

if __name__ == "__main__": train()
