# curate_native_bridge.py
"""
Usage example:
    python curate_native_bridge.py \
        demonstrations.jsonl \
        --cot cot_field \
        --answer answer_field \
        --data_output_dir ./output \
        --language fr \
        --model Qwen/Qwen2-7B \
        --token_budget 100000 \
        --max_output_tokens 2048 \
        --exclude path/to/exclude_data1 path/to/exclude_data2 \
        --debug
"""

import argparse
from build_evaluation import filter_reasoning
from curate_en_bridge import tokenization_function
from datasets import load_dataset, Dataset as HFDataset, Features, Value, Sequence
from global_mmlu_pilot import PREFIXES, construct_prompt
import json
import os
import pandas as pd
from transformers import AutoTokenizer
from utils import add_subject, add_question_data, apply_token_budget, filter_correct, filter_ids, \
    split_train_eval_test, save_dataset

CACHE_DIR = os.path.expandvars("${HF_HOME}")

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")

GRANITE_LANGUAGE2RESPONSE = {"en": ["Here is my thought process: ", "Here is my response: "],
                             "ms": ["Inilah proses pemikiran saya: ", "Inilah jawapan saya: "]}

def format_response(example, model, cot, answer, language):
    if model in {"Qwen/Qwen3-8B", "microsoft/Phi-4-reasoning", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"}: 
        return example[cot].strip() + "</think>" + "\n\n" + example[answer].strip()
    elif model == "ibm-granite/granite-4.0-h-tiny":
        # https://docs.vllm.ai/en/latest/api/vllm/reasoning/granite_reasoning_parser/
        return GRANITE_LANGUAGE2RESPONSE[language][0] + example[cot].strip() + "\n\n" + GRANITE_LANGUAGE2RESPONSE[language][1] \
            + example[answer].strip()
    else:
        raise NotImplementedError("Unrecognized model: {}".format(model))
        
def preprocess_function(example, tgt_language, metadata, prefixes, tgt_model, cot, answer):
    # fetch prompts and answers in tgt_language corresponding to question id in example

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
            
            example["output"] = format_response(example, tgt_model, cot, answer, tgt_language)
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
    
def main(demonstrations, cot, answer, data_output_dir, language, model, 
         token_budget, debug,
         exclude, max_output_tokens):
    # load input data
    demonstrations_list = []
    
    with open(demonstrations, "r", encoding="utf8") as f:
        demonstrations_list = [json.loads(line) for line in f]
        
    print("Loaded {} demonstration examples.".format(len(demonstrations_list)))
    
    print(demonstrations_list[0])    
        
    if debug:
        print("\n=== Debug: Check answer field in raw data ===")
        for i, ex in enumerate(demonstrations_list[:5]):
            print(f"Example {i}: answer field = {ex.get(answer, 'MISSING')}")
            
    print("Filtering dataset for correct answers")
    
    correct = filter_correct(demonstrations_list)
    
    if debug:
        print("\n=== Debug: Check answer field after filter_correct ===")
        for i, ex in enumerate(correct[:5]):
            print(f"Example {i}: answer field = {ex.get(answer, 'MISSING')}")
    
    data = filter_ids(correct, exclude)

    print("Filter for reasoning problems")
    
    metadata = {"Global MMLU": load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()}
    
    if debug:
        # Debug: Check for dict fields before creating HFDataset
        print("\n=== Checking for problematic dict fields ===")
        for i, example in enumerate(data):
            for key, value in example.items():
                if isinstance(value, dict):
                    print(f"Example {i}, ID: {example.get('id', 'N/A')}")
                    print(f"  Field '{key}' is a dict: {value}")
                    
    data = HFDataset.from_list(data)
    data = data.map(add_question_data, fn_kwargs={"question_data": metadata["Global MMLU"]})
    data = data.map(add_subject)
    
    data = data.filter(filter_reasoning)
    
    print("{} examples remaining after filtering for reasoning problems".format(len(data)))
    
    if debug:
        print("Showing first 10 examples")
        for ex in data[:10]:
            print(ex)
            
    # build training tuples
    print("Constructing training tuples")
    
    prefixes_df = pd.DataFrame()
    
    with open(os.path.expanduser(PREFIXES), "r") as f:
        prefixes_df = pd.read_csv(f)
        
    out_features = Features({"id": Value("string"),
                             "dataset": Value("string"),
                             "instruction": Value("string"),
                             "input": Value("string"),
                             "output": Value("string"),
                             "history": Sequence(Value("string")),
                             "model": Value("string"),
                             })
    
    # create HF dataset
    data = data.map(preprocess_function, 
                    fn_kwargs={"tgt_language": language, 
                               "metadata": metadata, 
                               "prefixes": prefixes_df,
                               "tgt_model": model,
                               "cot": cot,
                               "answer": answer},
                    features=out_features,
                    remove_columns=data.column_names,
                    num_proc=8)
    
    print("Filter those examples without valid training tuples")
    
    data = data.filter(lambda example: example["input"] != "" and example["output"] != "")
    
    print("{} examples remaining after filtering for valid training tuples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    print("Tokenizing dataset using model:", model)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = data.map(tokenization_function, batched=False, fn_kwargs={"tokenizer": tokenizer})
    
    print("Applying token budget and filtering for efficient reasoning:", token_budget)
    
    train_eval_test_ids = apply_token_budget(data, max_output_tokens, token_budget)
    
    print("Splitting dataset into train, val, test sets")
    
    data_dict = split_train_eval_test(data, train_eval_test_ids)
    
    print("Saving processed data to:", data_output_dir)

    save_dataset(data_dict, data_output_dir)

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Curate native-language bridge datasets.")
    parser.add_argument('demonstrations', type=str, help='Input JSONL file containing reasoning demonstrations.')
    parser.add_argument('--cot', type=str, required=True, help="Name of JSON field containing chain-of-thought.")
    parser.add_argument("--answer", type=str, required=True, help="Name of JSON field containing final answer.")
    parser.add_argument("--data_output_dir", type=str, required=True, help="Directory to save curated datasets.")
    parser.add_argument("--language", type=str, required=True, help="Target language.")
    parser.add_argument("--model", type=str, required=True, help="Model name for which the dataset is curated.")
    parser.add_argument("--token_budget", type=int, required=True, help="Token budget for the model.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")
    parser.add_argument("--exclude", type=str, nargs="+", required=False, help="Path to dataset whose examples should not be included (prevent train/test overlap)")
    parser.add_argument("--max_output_tokens", type=int, required=True, help="Maximum output tokens per example.")
    args = parser.parse_args()
    
    main(demonstrations=args.demonstrations, cot=args.cot, answer=args.answer, data_output_dir=args.data_output_dir, language=args.language, model=args.model, 
         token_budget=args.token_budget, debug=args.debug,
         exclude=args.exclude, max_output_tokens=args.max_output_tokens)