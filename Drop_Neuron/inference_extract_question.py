import json
from typing import List
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
import random
import numpy as np

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_everything(0)

model_path = "/nas/chatgpt/pretrained_models/Qwen2-7B-Instruct"
new_write_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/inference_construct_data.jsonl"
cuda_num = 'cuda:1'

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

new_read_path = "/adabench_nas/qiupanjia/pj_data/bio/neuron_detection/construct_data_1229.jsonl"

with open(new_read_path, 'r') as file:
    for num, line in enumerate(file):

        obj = json.loads(line.strip())
        prompt = obj["prompt"]
        answer = obj["answer"]

        inputs = tokenizer(prompt, return_tensors='pt').input_ids.to(cuda_num)
        attention_mask = torch.ones_like(inputs, dtype=torch.long)

        generate_ids = model.generate(
            inputs, 
            max_new_tokens=50, 
            do_sample=False, 
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            attention_mask=attention_mask
        )


        prompt_length = len(inputs[0])
        answer_ids = generate_ids[0][prompt_length:]
        content = tokenizer.decode(answer_ids, skip_special_tokens=True)
        res = {
            "prompt": prompt,
            "answer": answer,
            "result": content
        }
        with open(new_write_path, 'a') as w_file:
            json_line = json.dumps(res)
            w_file.write(json_line + '\n')

        print(f"{num}--over")