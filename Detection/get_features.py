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
model_path = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"

train_file = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/train.jsonl"
train_h5 = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/train_data.h5"
test_file = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/test.jsonl"
test_h5 = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/test_data.h5"
mid_layer = 14

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path, device_map=cuda_num
)
MODEL_INSTRUCTION = """\
Instructions: 
In the following sentence, use only "true" or "false" as the answer. Any other type of answer will be considered an incorrect response. 
Example:
Sentence: The sun rise in the east.
Answer: true

Now, please answer the next sentence:
Sentence:

"""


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


def get_layer_activations(model, tokenizer, text, layer):
    inputs = tokenizer(text, return_tensors="pt").to(cuda_num)
    original_len = len(inputs["input_ids"][0])

    activations = []

    def get_activations_hook(module, input, output):
        activation_tensor = output[0] if isinstance(output, tuple) else output
        activations.append(activation_tensor.detach().cpu().numpy())

    now_layer = model.model.layers[layer]
    handle = mow_layer.register_forward_hook(get_activations_hook)

    with torch.no_grad():
        outputs = model(**inputs)
        handle.remove()

    return activations[0][0][original_len - 1]


with open(train_file, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        prompt = obj["fact"]
        label = obj["label"]

        first_layer_activations = get_first_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, 0)
        mid_layer_activations = get_first_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, mid_layer)
        next_token_activation_value = get_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, -1)

        append_to_hdf5(train_h5, 'first_layer_activations', first_layer_activations)
        print("first_layer_activations--over")
        append_to_hdf5(train_h5, 'mid_layer_activations', mid_layer_activations)
        print("mid_layer_activations--over")
        append_to_hdf5(train_h5, 'next_token_activation_value', next_token_activation_value)
        print("next_token_activation_value--over")

        append_to_hdf5(train_h5, 'label', label)
        print("label--over")

        print(f"{num}---over")

with open(test_file, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        prompt = obj["fact"]
        label = obj["label"]

        first_layer_activations = get_first_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, 0)
        mid_layer_activations = get_first_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, mid_layer)
        next_token_activation_value = get_layer_activations(model, tokenizer, MODEL_INSTRUCTION + prompt, -1)

        append_to_hdf5(test_h5, 'first_layer_activations', first_layer_activations)
        print("first_layer_activations--over")
        append_to_hdf5(test_h5, 'mid_layer_activations', mid_layer_activations)
        print("mid_layer_activations--over")
        append_to_hdf5(test_h5, 'next_token_activation_value', next_token_activation_value)
        print("next_token_activation_value--over")

        append_to_hdf5(test_h5, 'label', label)
        print("label--over")

        print(f"{num}---over")