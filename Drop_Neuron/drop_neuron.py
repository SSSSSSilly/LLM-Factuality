import json
from typing import List
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
from datachain.llms.ant_openai import AntOpenAI
import h5py
import numpy as np
from transformers import AutoModel, AutoTokenizer
import torch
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
neuron_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/correct_data_sorted_indices_unrelated_top_to_button.txt"
final_write_path =  "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/inference_test_seed_0_drop_15_neuron_correct_0117.jsonl"
cuda_num = "cuda:0"

our_indices = []
with open(neuron_file, 'r') as file:
    for num, line in enumerate(file):
        if num > 15: # drop 1% qwen-7b
            break  
        # if num > 41: # drop 1% mistral-7b
        #     break
        item = line.strip()
        try:
            item = int(item)
        except ValueError:
            pass
        our_indices.append(item)

def drop_neurons_hook(module, input, output):

    output[0][0][0][our_indices] = 0

    return output

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num, output_hidden_states=True
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id


temperature_list = [1]
for temp in temperature_list:
    with open('/hxc13_nas/qiupanjia/python_project/long-fact-ours/prompt_data/test_prompt_new.txt', 'r') as file:
        lines = file.readlines()
        for index, line in enumerate(lines):
            text = line.strip()  
            prompt = text[2:]
            
            handle = model.model.layers[-1].register_forward_hook(drop_neurons_hook)

            inputs = tokenizer(prompt, return_tensors='pt').to(cuda_num)
            original_len = len(inputs["input_ids"][0])

            temperature = temp  
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=512,  
                    temperature=temperature,
                    num_return_sequences=1,
                    return_dict_in_generate=True,
                    output_hidden_states=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                hidden_states = output.hidden_states

            handle.remove()
            answer_ids = output['sequences'][0][original_len:]
            content = tokenizer.decode(answer_ids, skip_special_tokens=True)

            with open(final_write_path, 'a') as f:
                res = {
                    'prompt': prompt,
                    'result': content
                }
                f.write(f'{json.dumps(res)}\n')

            print(f"Finished processing the {index} prompts temperature: {temp} and saving the results.")