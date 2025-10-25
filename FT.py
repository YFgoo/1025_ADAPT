import os
import torch
import numpy as np
import time
from torch.distributed import init_process_group
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    AutoTokenizer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def init_distributed():
    local_rank = 0  
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        init_process_group(backend="nccl")
        torch.distributed.barrier()
    else:
        torch.cuda.set_device(local_rank)
    
    print(f"Rank {local_rank} 使用设备: {torch.cuda.current_device()}")
    

init_distributed()

dataset = load_dataset("json", data_files="/root/wyf/xf_OCR.jsonl", split="train")
print(dataset[0]) 

tokenizer = AutoTokenizer.from_pretrained(
    "/root/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
)
tokenizer.pad_token = tokenizer.eos_token

def preprocess(examples):
    texts = [t.replace("\ufb01", "fi").strip() for t in examples["text"]]
    tokenized = tokenizer(
        texts,
        max_length=256,
        truncation=True,
        padding="max_length",
        return_tensors="np"
    )
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "valid": [len(t) > 10 for t in texts]
    }

dataset = dataset.map(preprocess, batched=True, remove_columns=["text"])
dataset = dataset.filter(lambda x: x["valid"], batched=False)
dataset = dataset.remove_columns("valid")
dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=False
)


lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["embed_tokens"], 
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head"]     
)


def init_distributed():
    torch.cuda.set_device(0)
    print(f"使用单卡: {torch.cuda.current_device()}")

model = AutoModelForCausalLM.from_pretrained(
    "/root/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct",
    quantization_config=bnb_config,
    device_map={"": 0},
    max_memory={0: "22GiB"},
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)

model = get_peft_model(model, lora_config)
print(f"模型参数设备: {next(model.parameters()).device}")


training_args = TrainingArguments(
    output_dir="./wyf/llama3-8b-lora-ft-embedding-xf",
    per_device_train_batch_size=2,  
    gradient_accumulation_steps=2,
    optim="paged_adamw_8bit",
    learning_rate=1e-5,
    num_train_epochs=20,
    bf16=True,
    logging_steps=50,
    save_strategy="epoch",
    gradient_checkpointing=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

start_time = time.time()

trainer.train()

end_time = time.time()
elapsed_time = end_time - start_time

if trainer.is_world_process_zero():
    model.save_pretrained(training_args.output_dir)
    print(f"训练总时间: {elapsed_time / 60:.2f} 分钟")