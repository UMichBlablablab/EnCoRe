# Usage examples:
# Minimal (required args):
#   python scripts/curate_en_bridge.py \
#     --input_jsonl /path/to/input.jsonl \
#     --data_output_dir /path/to/output_dir
#
# Typical (with optional args):
#   python scripts/curate_en_bridge.py \
#     --input_jsonl /path/to/input.jsonl \
#     --data_output_dir /path/to/output_dir \
#     --reasoning_language en \
#     --tgt_language zh \
#     --model facebook/opt-350m \
#     --token_budget 100000
#
# Example with multiple exclusions (paths to datasets saved with datasets.save_to_disk):
#   python scripts/curate_en_bridge.py \
#     --input_jsonl /home/user/data/en_bridge.jsonl \
#     --data_output_dir /home/user/projects/processed \
#     --reasoning_language en \
#     --tgt_language zh \
#     --model facebook/opt-350m \
#     --token_budget 100000 \
#     --exclude /path/to/exclude_ds1 /path/to/exclude_ds2
#
# Example using a local tokenizer/model directory:
#   python scripts/curate_en_bridge.py \
#     --input_jsonl /home/user/data/en_bridge.jsonl \
#     --data_output_dir /home/user/projects/processed \
#     --model /home/user/models/my-local-tokenizer \
#     --token_budget 50000
#
# Example using a model that expects DeepSeek-style formatting for the target:
#   python scripts/curate_en_bridge.py \
#     --input_jsonl /home/user/data/en_bridge.jsonl \
#     --data_output_dir /home/user/projects/processed \
#     --reasoning_language en \
#     --tgt_language en \
#     --model deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \
#     --token_budget 20000

import argparse
from build_evaluation import filter_reasoning
from datasets import load_dataset, Dataset as HFDataset, Features, Value, Sequence
from global_mmlu_pilot import construct_prompt, PREFIXES
from utils import add_subject, add_question_data
import os
import pandas as pd
from transformers import AutoTokenizer
from utils import filter_ids, filter_correct, apply_token_budget, split_train_eval_test, save_dataset
import json

CACHE_DIR = os.path.expandvars("${HF_HOME}")

os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")

def detect_lang(text, model, threshold, lang_label):
    text = text.replace("\n", "")
    
    try:
        labels, probabilities = model.predict(text)
    except ValueError as e:
        print(f"Error in language detection for text: {text[:30]}...: {e}")
        return False
        
    if labels[0] == lang_label and probabilities[0] >= threshold:
        return True
    else:
        return False

def preprocess_function(example, tgt_language, metadata, prefixes, tgt_model, answer_field):
    
    end_think_tok = ""
    
    if tgt_model.startswith("deepseek-ai") or tgt_model.startswith("Qwen") or \
        tgt_model == "microsoft/Phi-4-reasoning":
        end_think_tok = "</think>"
    else:
        raise NotImplementedError("Unrecognized tgt_model: {}. Only DeepSeek R1 Distill models, Qwen models, and Phi 4 Reasoning supported currently.".format(tgt_model))
    
    key = "id" if "id" in example else "sample_id"
    try:
        if example["dataset"] == "Global MMLU":
            question = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "question"].values[0]
            option_a = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_a"].values[0]
            option_b = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_b"].values[0]
            option_c = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_c"].values[0]
            option_d = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_d"].values[0]
            
            subject = example[key].split("/")[0]
            
            temp_example = {
                "question": question,
                "option_a": option_a,
                "option_b": option_b,
                "option_c": option_c,
                "option_d": option_d,
                "subject": subject,
                "id": example[key]
            }
            
            example["input"] = construct_prompt(example=temp_example,
                                                language=tgt_language,
                                                prefixes_df=prefixes)["prompt"]
            
            example["output"] = example["thinking"] + end_think_tok + example[answer_field]
        else:
            raise NotImplementedError("Unrecognized dataset: {}. Only Global MMLU supported currently.".format(example["dataset"]))

        example["history"] = []
        example["instruction"] = ""
        
    except ValueError as e:
        print(f"Error processing example id {example[key]}")
        example["input"] = ""
        example["output"] = ""
        example["history"] = []
        example["instruction"] = ""
        
    return {
        "id": str(example[key]),
        "dataset": str(example["dataset"]),
        "instruction": example["instruction"],
        "input": example["input"],
        "output": example["output"],
        "history": example["history"],
        "model": str(example.get("model", ""))
    }

def tokenization_function(example, tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized = tokenizer(example["input"], 
                          text_target=example["output"], truncation=True, padding=True)

    for k, v in tokenized.items():
        example[k] = v

    return example

def _load_jsonl_resilient(path):
    records = []
    
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: skipping invalid JSON on line {i}")
                continue
            if "reference" in obj:
                del obj["reference"]
                
            if not "score" in obj:
                print(f"Warning: skipping record with missing score on line {i}")

                continue
            
            if not isinstance(obj["score"], bool):  
                if isinstance(obj["score"], float) and (obj["dataset"] == "UniMoral") and (obj["id"].startswith("RQ4")):
                    obj["score"] = obj["score"] >= 0.5
                else:
                    print(f"Warning: skipping record with non-boolean score on line {i}")
                
                    continue
                
            records.append(obj)
            
    if len(records) == 0:
        raise ValueError(f"No valid JSON records found in {path}")
    
    return records

def main(datapath, data_output_dir, reasoning_language, tgt_language, model, token_budget, 
         exclude, max_output_tokens, answer_field):
    print("Loading metadata for tgt_language:", tgt_language)
    
    gmmlu = load_dataset("CohereLabs/Global-MMLU", tgt_language)["test"].to_pandas()
    
    translations = pd.read_json(datapath, lines=True)

    def _ensure_list(v):
        if pd.isna(v):
            return []
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            return [v]
        if isinstance(v, str):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
                return [parsed]
            except Exception:
                return [v]
        return [v]

    if answer_field in translations.columns:
        translations[answer_field] = translations[answer_field].apply(_ensure_list)
    else:
        translations[answer_field] = [[] for _ in range(len(translations))]
    metadata = {"Global MMLU": gmmlu, "translations": translations}
    
    print("Loading dataset from:", datapath)
    
    data = _load_jsonl_resilient(datapath)
    
    print("Loaded {} examples".format(len(data)))
    
    data = filter_ids(data, exclude)
    
    print("Filtering dataset for correct answers")
    
    data = filter_correct(data)
    
    data = HFDataset.from_list(data)
    
    print("Filter for reasoning problems")
    
    data = data.map(add_subject)
    
    data = data.map(add_question_data, fn_kwargs={"question_data": metadata["Global MMLU"]})
    
    data = data.filter(lambda example: filter_reasoning(example))
    
    print("{} examples remaining after filtering for reasoning problems".format(len(data)))
    
    print("Filtering dataset for language:", reasoning_language)
    
    data = data.filter(lambda example: example["language"] == reasoning_language)
    
    print("{} examples remaining after filtering for language: {}".format(len(data), reasoning_language))

    print("Constructing training tuples")
    
    out_features = Features({"id": Value("string"),
                             "dataset": Value("string"),
                             "instruction": Value("string"),
                             "input": Value("string"),
                             "output": Value("string"),
                             "history": Sequence(Value("string")),
                             "model": Value("string"),
                             })
    
    prefixes_df = pd.DataFrame()
    
    with open(os.path.expanduser(PREFIXES), "r") as f:
        prefixes_df = pd.read_csv(f)
    
    data = data.map(preprocess_function, 
                    fn_kwargs={"tgt_language": tgt_language, 
                               "metadata": metadata, 
                               "prefixes": prefixes_df,
                               "tgt_model": model,
                               "answer_field": answer_field},
                    features=out_features,
                    remove_columns=data.column_names,
                    num_proc=8)
    
    print("Filter those examples without valid training tuples")
    
    data = data.filter(lambda example: example["input"] != "" and example["output"] != "")
    
    print("{} examples remaining after filtering for valid training tuples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    print("Tokenizing dataset using model:", model)
    
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = data.map(tokenization_function, 
                                        batched=False,
                                        fn_kwargs={"tokenizer": tokenizer}
                                        )
    
    print("Applying token budget and filter for efficient reasoning traces:", token_budget)
    
    train_test_eval_ids = apply_token_budget(data, max_output_tokens, token_budget)

    print("Splitting dataset into train, val, test sets")
    
    data_dict = split_train_eval_test(data, train_test_eval_ids)
    
    print("Saving processed data to:", data_output_dir)

    save_dataset(data_dict, data_output_dir)

if __name__ == "__main__":
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--input_jsonl", type=str, required=True, help="Path to your dataset")
    argparse.add_argument("--data_output_dir", type=str, required=True, help="Data output directory")
    argparse.add_argument("--reasoning_language", type=str, help="Reasoning language to filter for")
    argparse.add_argument("--tgt_language", type=str, help="Target language to filter for")
    argparse.add_argument("--model", type=str, help="Huggingface model name or path")
    argparse.add_argument("--token_budget", type=int, help="Token budget for training")
    argparse.add_argument("--exclude", type=str, nargs='+', help="Path to datasets to exclude")
    argparse.add_argument("--max_output_tokens", type=int, required=True, 
                          help="Maximum output tokens that a training instance can have")
    argparse.add_argument("--answer_field", type=str, required=True, help="Field name for the answer in the JSONL file")

    main(datapath=argparse.parse_args().input_jsonl, 
         data_output_dir=argparse.parse_args().data_output_dir,
         reasoning_language=argparse.parse_args().reasoning_language,
         tgt_language=argparse.parse_args().tgt_language,
         model=argparse.parse_args().model,
         token_budget=argparse.parse_args().token_budget,
         exclude=argparse.parse_args().exclude, 
         max_output_tokens=argparse.parse_args().max_output_tokens,
         answer_field=argparse.parse_args().answer_field)
