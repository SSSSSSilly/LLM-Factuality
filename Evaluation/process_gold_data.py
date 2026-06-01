import json
import os

test_prompt_path = "/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test.jsonl"
root = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/inference_error_gpt"

sample_num = 5
sample_num_list = []
for i in range(sample_num):
    sample_num_list.append(i+1)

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
    read_root = os.path.join(root, append_file)

    append_file_2 = f"atomic_generation_{generation}.jsonl"
    write_path = os.path.join(root, append_file_2)

    for number in range(all_len):
        append_name = f"{number}_generation_{generation}.jsonl"
        read_path = os.path.join(read_root, append_name)

        if not os.path.exists(read_path):
            res = {
                "index": number,
                "all_number": "None",
                "true_number": "None",
                "false_number": "None"
            }
            with open(write_path, 'a') as w_file:
                json_line = json.dumps(res)
                w_file.write(json_line + '\n')
            continue

        all_number = 0
        true_number = 0
        false_number = 0
        with open(read_path, 'r') as file:
            for num, line in enumerate(file):
                obj = json.loads(line.strip())
                index = obj["index"]
                fact = obj["fact"]
                response = obj["response"]
                if fact is None:
                    continue

                if "falied" in response.lower():
                    print(f"--generation:{generation}, number:{number}, index:{index}")
                    print(f"text:{fact}")
                if "true" in response:
                    true_number += 1
                else:
                    false_number += 1
                all_number += 1

        res = {
            "index": number,
            "all_number": all_number,
            "true_number": true_number,
            "false_number": false_number
        }

        with open(write_path, 'a') as w_file:
            json_line = json.dumps(res)
            w_file.write(json_line + '\n')