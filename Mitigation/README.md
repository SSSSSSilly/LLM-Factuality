# Mitigation

Multi_Inference:
- **model_path** = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"  
- **prompt_path** = '/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/test_sub.jsonl' # test_prompt 
- **write_root** = '/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct' # root path for inference 
- **sample_num** = 5  # Number of samples


## Multiple Sampling
```
python multi_inference.py
```

## Atomic Facts
- **Prepare('./get_atomic_facts.py')**  

Different Method: IRF, SA-IRF, EX-IRF
## IRF
```
python IRF.py
```

## SA-IRF
```
python SA-IRF.py
```

## EX-IRF
```
python EX-IRF.py
```