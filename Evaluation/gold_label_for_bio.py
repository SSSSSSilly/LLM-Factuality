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

reference_path = "/adabench_nas/qiupanjia/pj_data/bio/test_reference/question.jsonl"  # Details in readme
sample_num = 5
sample_num_list = []
for i in range(sample_num):
    sample_num_list.append(i + 1)

test_prompt_path = "/hxc13_nas/qiupanjia/python_project/long-fact-ours/prompt_data/test_prompt_new.txt"
gold_label_root = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/inference_error_gpt"
test_atomic_facts_root = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/test_atomic_facts"

GPT_INSTRUCTION = """\
Instructions:
1. Please help me to determine whether the following input sentence contains factual errors, if it does not contain factual errors, output "- true", if it contains factual errors, output "- false".
2. I'm also going to give you some auxiliary references that you can refer to just in case you don't know how to judge, so you can judge according to your own knowledge when you are sure.
3. If the reference text is unrelated to the input text, you judge the text according to your own cognition
4. You should output the answer starting with "- ". Do not include other formatting.
5. If there are factual errors, you need to point them out. And the explain starting with "- "

Example:
Reference 1: The sun rises in the east and sets in the west.
Reference 2: The sun appears during the day.
Text: The sun rises in the west.

Output:
- false
- The sun rises in the east.



Now the information is:
Reference 1:{reference1}
Reference 2:{reference2}
Reference 3:{reference3}
Reference 4:{reference4}
Reference 5:{reference5}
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


def count_lines_including_empty(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return sum(1 for line in file)
    except FileNotFoundError:
        print(f"Not Found: {file_path}")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 0


all_len = count_lines_including_empty(test_prompt_path)

ctxs_list = []
with open(reference_path, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        ctxs = obj["ctxs"]
        ctxs_list.append(ctxs)

for generation in sample_num_list:
    append_file = f"generation_{generation}"
    write_path = os.path.join(gold_label_root, append_file)

    if not os.path.exists(write_path):
        os.makedirs(write_path)
        print(f"Directory {write_path} created.")

    for number in range(all_len):
        append_name = f"{number}_.jsonl"
        final_write_path = os.path.join(write_path, append_name)

        append_name_2 = f"sample_{number}/{number}_generation_{generation}.jsonl"
        original_inference_actomic_facts_file = os.path.join(test_atomic_facts_root, append_file)

        p_list = []
        with open(original_inference_actomic_facts_file, 'r') as file:
            for num, line in enumerate(file):
                obj = json.loads(line.strip())
                facts = obj["atomic_facts"].split("\n")
                for fact in facts:
                    p_list.append(fact[2:])

        reference_list = []
        for ctxs in ctxs_list[number]:
            reference_list.append(ctxs["text"])

        for actomic_index, p in enumerate(p_list):
            gpt_prompt = GPT_INSTRUCTION.format_map(
                {"reference1": reference_list[0], "reference2": reference_list[1], "reference3": reference_list[2],
                 "reference4": reference_list[3], "reference5": reference_list[4], "text": p})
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