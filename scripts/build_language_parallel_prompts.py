# build_language_parallel_prompts.py
"""
Usage example:
python build_language_parallel_prompts.py \
    --data_output_dir ./output_data \
    --language es \
    --model deepseek-ai/DeepSeek-R1 \
    --token_budget 100000 \
    --max_out_tokens 2048

With exclusion list:
python build_language_parallel_prompts.py \
    --data_output_dir ./output_data \
    --language fr \
    --model meta-llama/Llama-4-Scout-17B-16E-Instruct \
    --token_budget 50000 \
    --max_out_tokens 1024 \
    --exclude path/to/exclude_ids.json
"""
import argparse
from build_evaluation import filter_reasoning
from datasets import load_dataset, Dataset
from evaluate_bbeh import load_system_prompt
from global_mmlu_pilot import construct_prompt as construct_gmmlu_prompt, PREFIXES
import os
import pandas as pd
from sft import construct_prefix
from transformers import AutoTokenizer
from utils import filter_ids, apply_token_budget, split_train_eval_test, save_dataset

os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")

def translate2en(example, english_df):
    eng_example = english_df[english_df["sample_id"] == example["sample_id"]].iloc[0]
    example["prompt_en"] = eng_example["prompt"]

    return example

def construct_prompt(example, language, model):
    example["instruction"] = construct_prefix(language)
    
    answer = example["prompt_en"]
    
    # fill empty thinking
    if model.startswith("deepseek-ai") or model == "microsoft/Phi-4-reasoning" or model.startswith("Qwen"):
        empty_thinking = "<think>\n\n</think>" 
    elif model == "mistralai/Ministral-3-14B-Reasoning-2512":
        empty_thinking = "[THINK]\n\n[/THINK]"
        answer = answer
    else:
        raise NotImplementedError("Please add empty thinking format for model: {}".format(model))
    
    # rename to match expected LLaMA Factory fields: https://github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md
    example["input"] = example["prompt"]

    example["output"] = empty_thinking + answer

    example["history"] = []

    return example
    
def build_chat(example, model, system_prompt=""):
    if model.startswith("deepseek-ai") or model.startswith("Qwen") or model == "microsoft/Phi-4-reasoning" \
        or model == "meta-llama/Llama-4-Scout-17B-16E-Instruct":
        example["in_chat"] = [
            {"role": "user", "content": example["input"]}
        ]
        
        example["out_chat"] = [
            {"role": "assistant", "content": example["output"]}
        ]
    elif model == "mistralai/Ministral-3-14B-Reasoning-2512":
        example["in_chat"] = [
            system_prompt,
            {"role": "user", "content": [{"type": "text", "text": example["input"]}]}
        ]
        
        example["out_chat"] = [
            {"role": "assistant", "content": example["output"]}
        ]
    else:
        raise NotImplementedError("Please add chat format for model: {}".format(model))
    return example
    
def preprocess_function(example, tokenizer, model):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # https://huggingface.co/deepseek-ai/DeepSeek-R1
    # https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507
    # https://huggingface.co/docs/transformers/main/chat_templating#model-training
    if model != "mistralai/Ministral-3-14B-Reasoning-2512":
        tokenized = tokenizer(example["formatted_in_chat"], 
                            text_target=example["formatted_out_chat"], 
                            truncation=True, 
                            padding=True)

        # Merge tokenized outputs into the example dict
        for k, v in tokenized.items():
            example[k] = v
    else:
        tokenized = tokenizer(example["formatted_in_chat"], 
                            text_target=example["output"], 
                            truncation=True, 
                            padding=True)

        # Merge tokenized outputs into the example dict
        for k, v in tokenized.items():
            example[k] = v
            
    return example

def main(data_output_dir, model, token_budget, language, datapath, max_out_tokens):
    with open(os.path.expanduser(PREFIXES), "r") as f:
        prefixes_df = pd.read_csv(f)
        print(prefixes_df.head())
        
    data = load_dataset("CohereLabs/Global-MMLU", language)["test"]
    english = load_dataset("CohereLabs/Global-MMLU", "en")["test"]
    
    print("Loaded {} samples from Global MMLU in language: {}".format(len(data), language))
    
    if datapath is not None:
        data = filter_ids(data, datapath)
    
    data = Dataset.from_list(data)
    data = data.filter(filter_reasoning)
    english = english.filter(lambda example: example["sample_id"] in data["sample_id"])
    
    print("Filtered to {} reasoning samples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    data = data.map(construct_gmmlu_prompt, fn_kwargs={"language": language,
                                                 "prefixes_df": prefixes_df})
    english = english.map(construct_gmmlu_prompt, fn_kwargs={"language": "en",
                                                       "prefixes_df": prefixes_df})
    
    english = english.to_pandas()
    
    data = data.map(translate2en, fn_kwargs={"english_df": english})
    
    data = data.map(construct_prompt, fn_kwargs={"language": language,
                                                 "model": model})

    system_prompt = ""
    if model == "mistralai/Ministral-3-14B-Reasoning-2512":
        system_prompt = load_system_prompt()
        
    data = data.map(build_chat, fn_kwargs={"model": model,
                                           "system_prompt": system_prompt})

    tokenizer = AutoTokenizer.from_pretrained(model)
 
    data = data.map(lambda x: {"formatted_in_chat": tokenizer.apply_chat_template(x["in_chat"], 
                                                                               tokenize=False, 
                                                                               add_generation_prompt=False)})
    
    print(data[0]["out_chat"])
    
    if model != "mistralai/Ministral-3-14B-Reasoning-2512":
        data = data.map(lambda x: {"formatted_out_chat": tokenizer.apply_chat_template(x["out_chat"], 
                                                                                tokenize=False, 
                                                                                add_generation_prompt=False)})
    print(data["formatted_in_chat"][0])
    print(type(data["formatted_in_chat"][0]))
    print(type(data["formatted_in_chat"]))
    
    data = data.map(preprocess_function, fn_kwargs={"tokenizer": tokenizer,
                                                    "model": model})
    
    train_eval_test_ids = apply_token_budget(data, max_out_tokens, token_budget)
    
    data_dict = split_train_eval_test(data, train_eval_test_ids)
 
    save_dataset(data_dict, data_output_dir)

if __name__ == "__main__":
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--data_output_dir", type=str, required=False, help="Data output directory")
    argparse.add_argument("--language", type=str, help="Language to train on")
    argparse.add_argument("--model", type=str, help="Huggingface model name or path")
    argparse.add_argument("--token_budget", type=int, help="Token budget for training")
    argparse.add_argument("--exclude", nargs="+", type=str, required=False, help="Path to HuggingFace dataset with sample_ids to exclude")
    argparse.add_argument("--max_out_tokens", type=int, required=True,
                          help="Maximum number of output tokens per example")
    main(data_output_dir=argparse.parse_args().data_output_dir,
         language=argparse.parse_args().language,
         model=argparse.parse_args().model,
         token_budget=argparse.parse_args().token_budget,
         datapath=argparse.parse_args().exclude,
         max_out_tokens=argparse.parse_args().max_out_tokens)