import json
import csv

result_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/best_result/IRF.jsonl"
# result_file = "/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/best_result/prm-new-fact_score.jsonl"
recall_k = 64 # parameter K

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

all_len = count_valid_jsonl_records(result_file)

best_generation_list = []
with open(result_file, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        generation = obj["best_generation"]
        best_generation_list.append(generation)

unfact_score = 0.0
multi_score = 0
error_score = 0
recall_score = 0
for i in range(all_len):
    best_generation = best_generation_list[i]
    error_path = f"/adabench_nas/qiupanjia/pj_data/bio/qwen2.5-14b-instruct/inference_error_gpt/atomic_generation_{best_generation}.jsonl"
    with open(error_path, 'r') as file:
        for num, line in enumerate(file):
            if num != i:
                continue
            obj = json.loads(line.strip())
            false_num = obj["false_number"]
            true_num = obj["true_number"]
            all_num = obj["all_number"]

            unfact_score += false_num*1.0/all_num
            if true_num > recall_k:
                recall_score += 1
            else:
                recall_score += true_num*1.0/recall_k
            multi_score += all_num
            error_score += false_num

prec = 1-unfact_score/100
re = recall_score/100
f1 = 2*prec*re/(prec+re)
print(f"Precision:{prec}")
print(f"Recall_{recall_k}:{re}")
print(f"F1:{f1}")