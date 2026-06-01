import os
import json
from typing import List
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
import re

model_path = "/nas/chatgpt/pretrained_models/Qwen2-7B-Instruct"
new_read_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/correct_data.jsonl"
write_path = '/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/correct_data_sorted_indices_unrelated_top_to_button.txt'
cuda_num = 'cuda:0'

count_list = [0] * 3584   #qwen2.5-7b
# count_list = [0] * 4096   #mistral-7b

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num
)


def get_activations_for_next_token(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt").to(cuda_num)
    original_len = len(inputs["input_ids"][0]) 

    activations = []

    def get_activations_hook(module, input, output):
        activation_tensor = output[0] if isinstance(output, tuple) else output
        activations.append(activation_tensor.detach().cpu().numpy())

    last_layer = model.model.layers[-1]
    handle = last_layer.register_forward_hook(get_activations_hook)

    with torch.no_grad():
        outputs = model(**inputs)

        handle.remove()

    return activations[0][0][original_len-1]

def get_last_k_percent_indices_by_value(data, k): # for example 80%,k=80
    total_length = len(data)

    percent_length = int(total_length * 0.01 * k )
    indexed_data = list(enumerate(data))

    sorted_indexed_data = sorted(indexed_data, key=lambda x: x[1])

    last_k_percent_indices = [index for index, value in sorted_indexed_data[-percent_length:]]
    return last_k_percent_indices  # index_list


def get_first_k_percent_indices_by_value(data, k):  # for example 30%, k=30
    total_length = len(data)

    percent_length = int(total_length * 0.01 * k)
    indexed_data = list(enumerate(data))

    sorted_indexed_data = sorted(indexed_data, key=lambda x: x[1])
    first_k_percent_indices = [index for index, value in sorted_indexed_data[:percent_length]]
    return first_k_percent_indices


if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

with open(new_read_path, 'r') as file:
    for num, line in enumerate(file):

        obj = json.loads(line.strip())
        prompt = obj["prompt"]
        answer = obj["answer"]

        inputs = tokenizer(prompt, return_tensors='pt').input_ids.to(cuda_num)
        prompt_length = len(inputs[0])

        generate_ids = model.generate(inputs, max_length = prompt_length + 10, do_sample=False, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,)

        answer_ids = generate_ids[0][prompt_length:]




        content = tokenizer.decode(answer_ids, skip_special_tokens=True)


        activation_value = get_activations_for_next_token(model, tokenizer, prompt)

        index = get_last_k_percent_indices_by_value(activation_value, 30)
        first_index = get_first_k_percent_indices_by_value(activation_value, 30)
        for neuron_index in index:
            count_list[neuron_index] += 1

sorted_indices = sorted(range(len(count_list)), key=lambda x: count_list[x], reverse=True)

with open(write_path, 'w') as file:
    for item in sorted_indices:
        file.write(f"{item}\n")