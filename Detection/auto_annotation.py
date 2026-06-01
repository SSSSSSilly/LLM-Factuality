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

cuda_num = 'cuda:1'
model_path = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"
train_prompt_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/train.jsonl"
directory_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/train_atomic_facts"  # atomic_fact
write_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/train_label"

# data for training detctor
false_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/false_data.jsonl"
true_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/internal_state/correct_data.jsonl"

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

GPT_INSTRUCTION = """\
Instructions:
Please help me to determine whether the following input sentence contains factual errors, if it does not contain factual errors, output "- true", if it contains factual errors, output "- false".
You should only output the answer starting with "- ". Do not include other formatting.
If there are factual errors, you need to point them out. And the explain starting with "- "

Example:
sentence:The sun rise in the west.
- false
- The sun rise in the east

Now the sentence is:

"""

chatgpt = AntOpenAI(
    model='gpt-4o-0513',
    api_key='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',
    aes_key='gs540iivzezmidi3',
    visitDomain='BU_nlp',
    visitBiz='BU_nlp_gpt4',
    visitBizLine='BU_nlp_gpt4_kexi',
    use_async_api=True,
)

try:
    files = os.listdir(directory_path)
    files = [f for f in files if os.path.isfile(os.path.join(directory_path, f))]
except Exception as e:
    print(f"Error: {directory_path}, not exist")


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


all_len = count_valid_jsonl_records(train_prompt_path)

for number in range(all_len):
    append_file = str(number) + "_.jsonl"
    sub_file = os.path.join(directory_path, append_file)
    if os.path.exists(sub_file):
        p_list = []
        with open(sub_file, 'r') as file:
            for num, line in enumerate(file):
                obj = json.loads(line.strip())
                facts = obj["atomic_facts"].split("\n")
                for fact in facts:
                    p_list.append(fact[2:])
        append_name = sub_file.split("/")[-1]

        final_write_path = os.path.join(write_path, append_name)

        for index, prompt in enumerate(p_list):
            inputs = tokenizer(MODEL_INSTRUCTION + prompt, return_tensors='pt').input_ids.to(cuda_num)
            generate_ids = model.generate(inputs, max_length=len(inputs[0]) + 10, do_sample=False, output_scores=True,
                                          return_dict_in_generate=True)
            prompt_length = len(inputs[0])
            answer_ids = generate_ids['sequences'][0][prompt_length:]

            scores = generate_ids['scores']
            probs = [torch.softmax(score, dim=-1) for score in scores]

            generated_probs = []
            generated_tokens = []

            for i, token_id in enumerate(answer_ids):
                generated_probs.append(probs[i][0][token_id].item())
                generated_tokens.append(tokenizer.decode(token_id))

            content = tokenizer.decode(answer_ids, skip_special_tokens=True)
            if "true" in content.lower() and "false" in content.lower():
                continue

            flag = 0
            label = 1
            self_conflict = 0

            for token, prob in zip(generated_tokens, generated_probs):
                if "true" in token.lower() or "false" in token.lower():
                    flag = 1
                    if "false" in token.lower():
                        label = 0
                        self_conflict = 1
                    break

            if label == 0 or flag == 0:  # flag == 0,don't output true or false
                label = 0
                res = {
                    "fact": prompt,
                    "label": label,
                    "self_conflict": self_conflict
                }
                with open(final_write_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')
                with open(false_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

                continue

            # output true

            response = chatgpt.generate(GPT_INSTRUCTION + prompt)
            res = response.split("\n")
            if response == "failed":
                print(f"--prompt:{prompt}--failed")
                continue
            if "true" in res[0].lower():  # gpt true, test model true
                res = {
                    "fact": prompt,
                    "label": label,
                    "self_conflict": self_conflict
                }
                with open(final_write_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

                with open(true_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

                continue
            else:  # gpt false , test model true
                print("--false response--")
                print(response)
                try:
                    inputs = tokenizer(MODEL_INSTRUCTION + res[1], return_tensors='pt').input_ids.to(cuda_num)
                    generate_ids = model.generate(inputs, max_length=len(inputs[0]) + 10, do_sample=False,
                                                  output_scores=True, return_dict_in_generate=True)
                    prompt_length = len(inputs[0])
                    answer_ids = generate_ids['sequences'][0][prompt_length:]

                    scores = generate_ids['scores']
                    probs = [torch.softmax(score, dim=-1) for score in scores]

                    generated_probs = []
                    generated_tokens = []

                    for i, token_id in enumerate(answer_ids):
                        generated_probs.append(probs[i][0][token_id].item())
                        generated_tokens.append(tokenizer.decode(token_id))

                    content = tokenizer.decode(answer_ids, skip_special_tokens=True)

                    flag2 = 0
                    th = 0.85

                    for token, prob in zip(generated_tokens, generated_probs):
                        if "true" in token.lower() or "false" in token.lower():
                            flag2 = 1
                            if "false" in token.lower() and prob > th:  # don't agree with gpt and prob>th
                                label = 1
                            else:  # agree with gpt,false but score<th
                                label = 0

                    if flag2 == 0:  # don't output true or false
                        label = 0

                    res = {
                        "fact": prompt,
                        "label": label,
                        "self_conflict": self_conflict
                    }
                    with open(final_write_path, 'a') as w_file:
                        json_line = json.dumps(res)
                        w_file.write(json_line + '\n')
                    if label == 1:
                        with open(true_path, 'a') as w_file:
                            json_line = json.dumps(res)
                            w_file.write(json_line + '\n')
                    else:
                        with open(false_path, 'a') as w_file:
                            json_line = json.dumps(res)
                            w_file.write(json_line + '\n')

                except IndexError:
                    print(f"IndexError: list index out of range for res: {res}")
                    continue
    else:
        print("File does not exist")

    print(f"-{number}-jsonl---over")
