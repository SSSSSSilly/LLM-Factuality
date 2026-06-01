import os
import json
import json
from typing import List
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import antllm.models
import re
import random

# process_data
file_paths = []
for root, dirs, files in os.walk("/hxc13_nas/qiupanjia/python_project/factoscope_data/dataset_train"): #LLM factoscope
    for file in files:
        if file.endswith(".json"):
            file_paths.append(os.path.join(root, file))

file_name = []
for file_path in file_paths:
    file_name.append(file_path.split('/')[-1][:-13])


for current_file_path in file_paths:
    with open(current_file_path, 'r') as file:
        data = json.load(file)

        if len(data) > 100:
            sampled_data = random.sample(data, 100)
        else:
            sampled_data = data

        for entry in sampled_data:
            res = {
                "prompt":entry['prompt'],
                "answer":entry['answer']
            }
            with open("/adabench_nas/qiupanjia/pj_data/bio/neuron_detection/construct_data_1229.jsonl", 'a') as w_file:
                json_line = json.dumps(res)
                w_file.write(json_line + '\n')