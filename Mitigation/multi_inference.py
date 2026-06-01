import json
from typing import List
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
import random
import numpy as np

model_path = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"
prompt_path = '/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test_sub.jsonl' # test_prompt
write_root = '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct'
cuda_num = 'cuda:1'

sample_num = 5  # Number of samples
sample_num_list = []
for i in range(sample_num):
    sample_num_list.append(i+1)

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

for s_num in sample_num_list:
    append_name = f"inference_test_generation_{s_num}.jsonl"
    new_write_path = os.path.join(write_root, append_name)

    with open(prompt_path, 'r') as file:
        for num, line in enumerate(file):

            obj = json.loads(line.strip())
            prompt = obj["prompt"]
            source = obj["source"]

            inputs = tokenizer(prompt, return_tensors='pt').input_ids.to(cuda_num)

            attention_mask = torch.ones_like(inputs, dtype=torch.long)

            generate_ids = model.generate(
                inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                attention_mask=attention_mask
            )

            prompt_length = len(inputs[0])
            answer_ids = generate_ids[0][prompt_length:]
            content = tokenizer.decode(answer_ids, skip_special_tokens=True)
            res = {
                "prompt": prompt,
                "result": content,
                "source": source
            }
            with open(new_write_path, 'a') as w_file:
                json_line = json.dumps(res)
                w_file.write(json_line + '\n')