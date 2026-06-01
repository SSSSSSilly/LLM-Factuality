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

cuda_num = "cuda:0"
model_path = "/nas/chatgpt/pretrained_models/Qwen2-7B-Instruct"

true_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/sample_true_data.jsonl"
false_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/sample_false_data.jsonl"

save_true_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/sample_true_data.h5"
save_false_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/sample_false_data.h5"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num
)

def append_to_hdf5(file_path, dataset_name, new_data):
    new_data = np.expand_dims(new_data, axis=0)
    with h5py.File(file_path, 'a') as f:
        if dataset_name in f:
            dset = f[dataset_name]
            current_size = dset.shape[0]
            new_size = current_size + new_data.shape[0]
            dset.resize((new_size, *new_data.shape[1:]))
            dset[current_size:] = new_data
        else:
            f.create_dataset(dataset_name, data=new_data, maxshape=(None, *new_data.shape[1:]))
 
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

def get_k_layer_activations(model, tokenizer, text, k):
    inputs = tokenizer(text, return_tensors="pt").to(cuda_num)
    original_len = len(inputs["input_ids"][0]) 

    activations = []

    def get_activations_hook(module, input, output):
        activation_tensor = output[0] if isinstance(output, tuple) else output
        activations.append(activation_tensor.detach().cpu().numpy())

    first_layer = model.model.layers[k]
    handle = first_layer.register_forward_hook(get_activations_hook)

    with torch.no_grad():
        outputs = model(**inputs)
        handle.remove()

    return activations[0][0][original_len-1]

with open(true_file, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        prompt = obj["prompt"]

        for i in range(28):
            k_layer_activations = get_k_layer_activations(model, tokenizer, prompt, i)

            append_to_hdf5(save_true_file, f'{i}_layer_activations', k_layer_activations)
            print(f"{num}_{i}_layer_activations--over")

        print(f"true--{num}--over")

with open(false_file, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        prompt = obj["prompt"]

        for i in range(28):
            k_layer_activations = get_k_layer_activations(model, tokenizer, prompt, i)

            append_to_hdf5(save_false_file, f'{i}_layer_activations', k_layer_activations)
            print(f"{num}_{i}_layer_activations--over")

        print(f"true--{num}--over")