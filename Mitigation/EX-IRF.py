from transformers import BertTokenizer, BertModel
import torch
import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import joblib
from typing import List
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
import h5py
from transformers import AutoModel, AutoTokenizer
import random
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import torch.optim as optim
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
import warnings

warnings.filterwarnings("ignore")

cuda_num = "cuda:0"
model_path = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"
test_prompt_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test_sub.jsonl"

detector_path = '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/classifier_model/our_mlp_model.pth'
scaler_activations_loaded = joblib.load(
    '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/classifier_model/scaler_activations.pkl')

write_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/best_result/EX-IRF.jsonl"
read_root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/test_atomic_facts"  # atomic_facts of test inference

feature_dim = 5120  # 3584 for qwen2.5-7b; 4096 for mistral-7b; 5120 for qwen2.5-7b
global_weight = 0.4  # external weight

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


def get_file_names(folder_path):
    file_names = os.listdir(folder_path)
    return file_names


def get_self_conflict_weight(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors='pt').input_ids.to(cuda_num)
    generate_ids = model.generate(inputs, max_length=len(inputs[0]) + 10, do_sample=False, output_scores=True,
                                  return_dict_in_generate=True)
    prompt_length = len(inputs[0])
    answer_ids = generate_ids['sequences'][0][prompt_length:]
    content = tokenizer.decode(answer_ids, skip_special_tokens=True)

    scores = generate_ids['scores']
    probs = [torch.softmax(score, dim=-1) for score in scores]

    generated_probs = []
    generated_tokens = []

    for i, token_id in enumerate(answer_ids):
        generated_probs.append(probs[i][0][token_id].item())
        generated_tokens.append(tokenizer.decode(token_id))

    content = tokenizer.decode(answer_ids, skip_special_tokens=True)

    if "true" in content.lower() and "false" in content.lower():
        return 0

    for token, prob in zip(generated_tokens, generated_probs):
        if "true" in token.lower() or "false" in token.lower():
            if "false" in token.lower():
                return 1 - prob

    return 0


def get_self_conflict(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors='pt').input_ids.to(cuda_num)
    generate_ids = model.generate(inputs, max_length=len(inputs[0]) + 10, do_sample=False, output_scores=True,
                                  return_dict_in_generate=True)
    prompt_length = len(inputs[0])
    answer_ids = generate_ids['sequences'][0][prompt_length:]
    content = tokenizer.decode(answer_ids, skip_special_tokens=True)

    if "true" in content.lower() and "false" in content.lower():
        return 0

    if "false" in content.lower():
        return 1

    return 0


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

    return activations[0][0][original_len - 1]


def count_valid_jsonl_records(file_path):
    count = 0
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    try:
                        json.loads(line)
                        count += 1
                    except json.JSONDecodeError:
                        print(f"Error {line.strip()}")
        return count
    except FileNotFoundError:
        print(f"Not Found: {file_path}")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 0


class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out


input_size = feature_dim
hidden_size = 256
num_classes = 2

mlp_model = SimpleMLP(input_size, hidden_size, num_classes)
mlp_model.load_state_dict(torch.load(detector_path))
mlp_model.eval()

all_len = count_valid_jsonl_records(test_prompt_path)

for i in range(all_len):
    file = f"sample_{i}"
    read_path = os.path.join(read_root, file)
    file_name = get_file_names(read_path)

    text_file_list = []
    score_list = [0.0] * 5
    facts_len_list = []

    for index, new_name in enumerate(file_name):
        fact_list = []
        text_file_list.append(new_name)
        new_read_path = os.path.join(read_path, new_name)

        with open(new_read_path, 'r') as file:
            for num, line in enumerate(file):
                obj = json.loads(line.strip())
                facts = obj["atomic_facts"].split("\n")
                for fact in facts:
                    fact_list.append(fact[2:])
        facts_len_list.append(len(fact_list))

        for fact in fact_list:
            self_conflict = get_self_conflict_weight(model, tokenizer, MODEL_INSTRUCTION + fact)
            if self_conflict:
                score_list[index] += global_weight
                continue
            activation_value = get_activations_for_next_token(model, tokenizer, MODEL_INSTRUCTION + fact)
            standardized_activations = scaler_activations_loaded.transform(activation_value.reshape(1, -1)).flatten()

            inputs = torch.tensor(standardized_activations).float().unsqueeze(0)

            with torch.no_grad():
                outputs = mlp_model(inputs)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted_class = torch.max(outputs, 1)
                score_list[index] += predicted_class.item()

    max_value = max(score_list)
    first_max_index = score_list.index(max_value)
    best_inference_file = text_file_list[first_max_index]
    best_generation = best_inference_file.split(".")[0][-1]

    res = {
        "index": i,
        "best_inference_file": text_file_list[first_max_index],
        "score_list": score_list,
        "first_max_index": first_max_index,
        "best_generation": best_generation
    }

    with open(write_path, 'a') as w_file:
        json_line = json.dumps(res)
        w_file.write(json_line + '\n')
