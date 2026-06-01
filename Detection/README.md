# Detection

## Inference

- **model_path** = "/nas/chatgpt/pretrained_models/Qwen2.5-14B-Instruct"
- **prompt_path** = '/adabench_nas/qiupanjia/pj_data/long-fact-object/prompt_data/train.jsonl' # train_prompt for detector
- **new_write_path** = "/adabench_nas/qiupanjia/pj_data/long-fact-object/qwen2.5-14b-instruct/inference_train.jsonl"

```
python train_inference.py
```
## Atomic Facts
```
python ./get_atomic_facts.py
```

## Annotation
```
python auto_annotation.py
```

## Get Intrinsic Representa
```
python get_features.py
```

## Train Detector
```
python train_detector.py
```