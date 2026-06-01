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
nltk.data.path.append('/hxc13_nas/qiupanjia/python_project/nltk_data')
from nltk.tokenize import sent_tokenize
from nltk import tokenize

read_root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct"
write_root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/test_atomic_facts"
prompt_path = '/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test_sub.jsonl' # test_prompt 

sample_num = 5 
sample_num_list = []
for i in range(sample_num):
    sample_num_list.append(i+1)


def detect_initials(text):
  pattern = r'[A-Z]\. ?[A-Z]\.'
  match = re.findall(pattern, text)
  return [m for m in match]

def fix_sentence_splitter(curr_sentences, initials):
  """Fix sentence splitter issues."""
  for initial in initials:
    if not np.any([initial in sent for sent in curr_sentences]):
      alpha1, alpha2 = [t.strip() for t in initial.split('.') if t.strip()]

      for i, (sent1, sent2) in enumerate(
          zip(curr_sentences, curr_sentences[1:])
      ):
        if sent1.endswith(alpha1 + '.') and sent2.startswith(alpha2 + '.'):
          # merge sentence i and i+1
          curr_sentences = (
              curr_sentences[:i]
              + [curr_sentences[i] + ' ' + curr_sentences[i + 1]]
              + curr_sentences[i + 2 :]
          )
          break

  sentences, combine_with_previous = [], None

  for sent_idx, sent in enumerate(curr_sentences):
    if len(sent.split()) <= 1 and sent_idx == 0:
      assert not combine_with_previous
      combine_with_previous = True
      sentences.append(sent)
    elif len(sent.split()) <= 1:
      assert sent_idx > 0
      sentences[-1] += ' ' + sent
    elif sent[0].isalpha() and not sent[0].isupper() and sent_idx > 0:
      assert sent_idx > 0, curr_sentences
      sentences[-1] += ' ' + sent
      combine_with_previous = False
    elif combine_with_previous:
      assert sent_idx > 0
      sentences[-1] += ' ' + sent
      combine_with_previous = False
    else:
      assert not combine_with_previous
      sentences.append(sent)

  return sentences

ATOMIC_FACT_INSTRUCTION = """\
Instructions:
1. You are given a sentence. Your task is to break the sentence down into a list of atomic facts.
2. An atomic fact is a sentence containing a singular piece of information.
3. Each atomic fact in the outputted list should check a different piece of information.
4. Use the example to learn how to do this.
5. You should only output the atomic facts as a list, with each item starting with "- ". Do not include other formatting.
6. If a demonstrative pronoun is present, you need to convert it to the related noun based on the previous content.
7. You should get the full name from the Original prompt and write the full name in each output atomic fact.

Example:
Original prompt: \"Tell me o bio of Marco John.\"
Previous content: \"Marco John was born in London. \"
Sentence: \"He is smart and raised by his mother and father until 11 years old.\"
Claims:
- Marco John is smart.
- Marco John was raised by his mother and father.
- Marco John was raised by his mother and father until 11 years old.

Now the information is:


"""

chatgpt = AntOpenAI(
    model = 'gpt-4o',
    api_key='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',
    aes_key='gs540iivzezmidi3',
    visitDomain = 'BU_nlp',
    visitBiz = 'BU_nlp_gpt4',
    visitBizLine = 'BU_nlp_gpt4_kexi',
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

all_len = count_valid_jsonl_records(prompt_path)

for i in range(all_len):
    file = f"sample_{i}"
    write_path = os.path.join(write_root, file)
    if not os.path.exists(write_path):
        os.makedirs(write_path)
        print(f"Directory {write_path} created.")
    for generation in sample_num_list:
        append_new = f"inference_test_generation_{generation}.jsonl"
        new_read_path = os.path.join(read_root, append_new)

        with open(new_read_path, 'r') as file:
            for num, line in enumerate(file):
                if num != i:
                    continue
                obj = json.loads(line.strip())
                prompt = obj["prompt"]
                inference = obj["result"]

                sentences = []
                paragraph = inference.replace("\n","")

                if not paragraph:
                    print(num)
                    print("---None---")
                    continue

                initials = detect_initials(paragraph)
                curr_sentences = tokenize.sent_tokenize(paragraph)

                if "sorry" in curr_sentences[0].lower():
                    continue

                curr_sentences_2 = tokenize.sent_tokenize(paragraph)
                curr_sentences = fix_sentence_splitter(curr_sentences, initials)
                curr_sentences_2 = fix_sentence_splitter(curr_sentences_2, initials)

                assert curr_sentences == curr_sentences_2, (
                    paragraph,
                    curr_sentences,
                    curr_sentences_2,
                )

                sentences += curr_sentences
                append_name = f"{num}_generation_{generation}.jsonl" # num 第几条prompt样本
                final_write_path = os.path.join(write_path, append_name)

                pre_sentence = ""

                for index, sentence in enumerate(sentences):
                    
                    if index == 0:
                        pre_sentence = ""
                        if "Generate according to" in sentence:
                            sentence = sentence.split(":")[1]
                    else:
                        pre_sentence += sentences[index-1]
                    
                    if index == len(sentences) - 1:
                        if not sentence.endswith((".", "!")):
                            continue

                    p = f"Original prompt:\"{prompt}\",Previous content:\"{pre_sentence}\",Sentence: \"{sentence}\",Claims:"
                        
                    all_prompt = ATOMIC_FACT_INSTRUCTION + p

                    response = chatgpt.generate(all_prompt) 

                    if response == "failed":
                        time.sleep(30)
                        response = chatgpt.generate(all_prompt) 
                        if response == "failed":
                            print(f"--prompt index--{num}--sentence index:{index}--failed")
                            continue
                        else:
                            res_response = {
                                'sentence_index': index,
                                'sentence': sentence, 
                                'atomic_facts': response
                            }
                            with open(final_write_path, 'a') as w_file:
                                json_line = json.dumps(res_response)
                                w_file.write(json_line + '\n')
                    else:
                        res_response = {
                            'sentence_index': index,
                            'sentence': sentence, 
                            'atomic_facts': response
                        }

                        with open(final_write_path, 'a') as w_file:
                            json_line = json.dumps(res_response)
                            w_file.write(json_line + '\n')

                print(num)
                print(f"generation:{generation}---over---")
