from datachain.llms.ant_openai import AntOpenAI
import os
import asyncio
import hashlib
import json
import logging
import random
import time
from datetime import datetime
from html import unescape
from typing import Dict, List, Optional
import pandas as pd
from tqdm import tqdm
import re
import csv
import time
import nltk
import numpy as np

sample_num = 5
sample_num_list = []
for i in range(sample_num):
    sample_num_list.append(i + 1)

test_prompt_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test.jsonl"
gold_label_root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/inference_error_gpt"
test_atomic_facts_root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/test_atomic_facts"

GPT_INSTRUCTION = """\
Instructions:
1. Please help me to determine whether the following input sentence contains factual errors, if it does not contain factual errors, output "- true", if it contains factual errors, output "- false".
2. You should output the answer starting with "- ". Do not include other formatting.
3. If there are factual errors, you need to point them out. And the explain starting with "- "

Example:
Text: The sun rises in the west.

Output:
- false
- The sun rises in the east.



Now the text is:
Text:{text}

Output:


"""

chatgpt = AntOpenAI(
    model='gpt-4o',
    api_key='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',
    aes_key='gs540iivzezmidi3',
    visitDomain='BU_nlp',
    visitBiz='BU_nlp_gpt4',
    visitBizLine='BU_nlp_gpt4_kexi',
    use_async_api=True,
)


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
                        print(f"Error: {line.strip()}")
        return count
    except FileNotFoundError:
        print(f"Not Found: {file_path}")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 0


all_len = count_valid_jsonl_records(test_prompt_path)

for generation in sample_num_list:
    append_file = f"generation_{generation}"
    write_path = os.path.join(gold_label_root, append_file)

    if not os.path.exists(write_path):
        os.makedirs(write_path)
        print(f"Directory {write_path} created.")

    for number in range(all_len):

        append_name = f"{number}_generation_{generation}.jsonl"  #
        final_write_path = os.path.join(write_path, append_name)

        append_name_2 = f"sample_{number}/{number}_generation_{generation}.jsonl"
        original_inference_actomic_facts_file = os.path.join(test_atomic_facts_root, append_file)

        p_list = []
        if not os.path.exists(original_inference_actomic_facts_file):
            print(f"{generation}---{number}--not exist")
            continue
        with open(original_inference_actomic_facts_file, 'r') as file:
            for num, line in enumerate(file):
                obj = json.loads(line.strip())
                facts = obj["atomic_facts"].split("\n")
                for fact in facts:
                    p_list.append(fact[2:])

        for actomic_index, p in enumerate(p_list):
            gpt_prompt = GPT_INSTRUCTION.format_map({"text": p})
            response = chatgpt.generate(gpt_prompt)

            if response == "failed":
                time.sleep(30)
                response = chatgpt.generate(gpt_prompt)
                if response == "failed":
                    res = {
                        "index": actomic_index,
                        "fact": p,
                        "response": response
                    }
                    with open(final_write_path, 'a') as w_file:
                        json_line = json.dumps(res)
                        w_file.write(json_line + '\n')

                else:
                    res = {
                        "index": actomic_index,
                        "fact": p,
                        "response": response
                    }

                    with open(final_write_path, 'a') as w_file:
                        json_line = json.dumps(res)
                        w_file.write(json_line + '\n')


            else:
                res = {
                    "index": actomic_index,
                    "fact": p,
                    "response": response
                }

                with open(final_write_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

        print(f"--{number}--over--")