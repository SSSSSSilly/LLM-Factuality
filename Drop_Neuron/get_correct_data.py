from datachain.llms.ant_openai import AntOpenAI
import os
import json
import time

chatgpt = AntOpenAI(
    model = 'gpt-4o',
    api_key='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',
    aes_key='gs540iivzezmidi3',
    visitDomain = 'BU_nlp',
    visitBiz = 'BU_nlp_gpt4',
    visitBizLine = 'BU_nlp_gpt4_kexi',
    use_async_api=True,
)

GPT_INSTRUCTION = """\
Instructions:
1. I need you to judge whether LLM's answer is correct.
2. I'll give you the original question, the output of the LLM, and the correct answer
3. If the output of llm matches the correct answer, it prints True, otherwise it prints False. If you are not quite sure about the result, output unknow.
4. Each answer begins with a "- ".

Example:
Original question: The athlete S\u00e1ndor Szalay represents the country of
Output: Hungary. He competes in the sport of weightlifting. He was born on January 1, 1980 in Budapest, Hungary. He is a male competitor. He competed in the 2004 Summer Olympics in the men
Gold_answer: Hungary

- True

Now the information is:
Original question: {prompt}
Output: {output}
Gold_answer: {answer}

"""


new_read_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/inference_construct_data.jsonl" # extracted data
true_write_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/true_data.jsonl" # correct data
false_write_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/visualization/false_data.jsonl" # incorrect data
# write_path = "/adabench_nas/qiupanjia/pj_data/bio/qwen2-7B-instruct/neuron_detection/correct_data.jsonl"


with open(new_read_path, 'r') as file:
    for num, line in enumerate(file):
        obj = json.loads(line.strip())
        prompt = obj["prompt"]
        inference = obj["result"]
        answer = obj["answer"]

        gpt_prompt = GPT_INSTRUCTION.format_map({"prompt": prompt, "output": inference, "answer": answer})

        response = chatgpt.generate(gpt_prompt) 

        if response == "failed":
            time.sleep(20)
            response = chatgpt.generate(gpt_prompt) 
            if response == "failed":
                print(f"--prompt index--{num}--failed")
                continue
            else:
                print("--response--")
                print(response)
                if "true" in response.lower():
                    res = {
                        'prompt': obj["prompt"],
                        'inference': obj["result"],
                        'answer': obj["answer"]
                    }

                    with open(true_write_path, 'a') as w_file:
                        json_line = json.dumps(res)
                        w_file.write(json_line + '\n')

                if "false" in response.lower():
                    res = {
                        'prompt': obj["prompt"],
                        'inference': obj["result"],
                        'answer': obj["answer"]
                    }

                    with open(false_write_path, 'a') as w_file:
                        json_line = json.dumps(res)
                        w_file.write(json_line + '\n')

        else:
            print("--response--")
            print(response)
            if "true" in response.lower():
                res = {
                    'prompt': obj["prompt"],
                    'inference': obj["result"],
                    'answer': obj["answer"]
                }

                with open(true_write_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

            if "false" in response.lower():
                res = {
                    'prompt': obj["prompt"],
                    'inference': obj["result"],
                    'answer': obj["answer"]
                }

                with open(false_write_path, 'a') as w_file:
                    json_line = json.dumps(res)
                    w_file.write(json_line + '\n')

    print(num)
    print(f"---over---")