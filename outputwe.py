import jsonlines
import torch
import numpy as np
import time
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM 
import csv
import re


DATASET_PATH = "/root/wyf/cleaned_weather.csv"
JSONL_PATH = "/root/wyf/weather.jsonl"
BASE_MODEL_PATH = "/root/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct"
FINETUNED_MODEL_PATH = "/root/wyf/llama3-8b-lora-ft-embedding-weather"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token  
tokenizer.padding_side = "left" 
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,  
    output_hidden_states=True
)
model = PeftModel.from_pretrained(base_model, FINETUNED_MODEL_PATH)
model = model.to(torch.float32)  


def load_texts(jsonl_path):
    texts = []
    with jsonlines.open(jsonl_path) as reader:
        for obj in reader:
            clean_text = re.sub(r'[\n\u200b\u200c\u200d]', ' ', obj['text'])
            texts.append(clean_text)
    return " ".join(texts)

full_text = load_texts(JSONL_PATH)


def get_dimension_terms():
   
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader) 
    return [col.strip() for col in header if col.strip()]

dimension_terms = get_dimension_terms()

def get_word_embeddings(terms, model, tokenizer):
    embeddings = {}
    for term in terms:
        inputs = tokenizer(term, 
                         return_tensors="pt",
                         padding=True,
                         truncation=True,
                         max_length=512)
        
        model_inputs = {
            "input_ids": inputs.input_ids.to(model.device),
            "attention_mask": inputs.attention_mask.to(model.device)
        }
        
        with torch.no_grad():
            outputs = model(**model_inputs)
        
        last_hidden = outputs.hidden_states[-1]
        avg_embedding = torch.mean(
            last_hidden.to(torch.float32),  
            dim=1
        ).squeeze().cpu().to(torch.float32).numpy()  
        
        embeddings[term] = avg_embedding
    return embeddings

start_time = time.time()  
term_embeddings = get_word_embeddings(dimension_terms, model, tokenizer)
end_time = time.time()    

elapsed = end_time - start_time
print(f"提取词向量总耗时：{elapsed:.2f} 秒")


def normalize_embeddings(embeddings_dict):
   
    vectors = np.array(list(embeddings_dict.values()))
    
  
    scaler = StandardScaler()
    normalized_vectors = scaler.fit_transform(vectors)
    

    l2_norms = np.linalg.norm(normalized_vectors, axis=1, keepdims=True)
    l2_normalized = normalized_vectors / l2_norms

    return {term: l2_normalized[i] for i, term in enumerate(embeddings_dict.keys())}

normalized_embeddings = normalize_embeddings(term_embeddings)


SAVE_PATH = "/root/wyf/weather_embeddings.npy"
np.save(SAVE_PATH, normalized_embeddings)
print(f"向量已保存至：{SAVE_PATH}")


for term, vec in list(normalized_embeddings.items())[:5]:
    print(f"{term}: 向量维度{vec.shape}，范数{np.linalg.norm(vec):.4f}")