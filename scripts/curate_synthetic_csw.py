# Usage: python curate_synthetic_csw.py \
#   --input path/to/input.jsonl \
#   --p 0.5 \
#   --language es \
#   --model meta-llama/Llama-2-7b-hf \
#   --token_budget 1000000 \
#   --data_output_dir path/to/output \
#   --max_output_tokens 2048 \
#   [--exclude path/to/exclude_dataset]


import argparse
from build_evaluation import filter_reasoning
from curate_en_bridge import tokenization_function
from datasets import load_dataset, Dataset, Features, Value, Sequence
from global_mmlu_pilot import PREFIXES
import json
import os
import pandas as pd
import random
import tqdm
from transformers import AutoTokenizer
from utils import add_subject, add_question_data, preprocess_function, filter_correct, filter_ids, \
    apply_token_budget, split_train_eval_test, save_dataset

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")

def main(input: str, p: float, language: str, model: str, token_budget: int, data_output_dir: str, 
         exclude: str, max_output_tokens: int):
    """Example entry: { "model": "Qwen3-Next-80B-A3B-Thinking", "dataset": "Global MMLU",
    "language": "en", "input": "<|im_start|>user The following are multiple choice questions
    (with answers) about moral scenarios."""
    with open(input, 'r', encoding='utf-8') as f:
        data = f.readlines()
        
    entries = []
    
    for line in tqdm.tqdm(data):
        entry = json.loads(line)
        
        entries.append(entry)
        
    print("Loaded {} entries.".format(len(entries)))
    
    print("Filtering dataset for correct answers")
    
    correct = filter_correct(entries)
    
    correct = filter_ids(correct, exclude)
    
    print("Filter for reasoning problems")
    
    csw = Dataset.from_list(correct)
    
    metadata = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    csw = csw.map(add_question_data, fn_kwargs={"question_data": metadata})
    
    csw = csw.map(add_subject)
    
    data = csw.filter(filter_reasoning)
    
    print("{} examples remaining after filtering for reasoning problems".format(len(data)))
    
    print("Splicing together code-switched reasoning data")
    
    csw = []
    
    for i in tqdm.tqdm(range(len(data))):
        entry = data[i]
        
        if "sentences" not in entry:
            sentences = entry["thinking"].split("\n") 
            
            formatting = []
            formatting_idxs = []
            
            for i, s in enumerate(sentences):
                if (s.strip() == "") or (not any(c.isalpha() for c in s)):
                    formatting.append(s)
                    formatting_idxs.append(i)
            
            entry["sentences"] = sentences
            entry["formatting"] = formatting 
            entry["formatting_idxs"] = formatting_idxs
        en_sentences = entry["sentences"]
        tgt_lang_sentences = entry["translation"].split("\n")
        
        key = "id" if "id" in entry else "sample_id"
        if len(en_sentences) != len(tgt_lang_sentences):
            print("Warning: Number of sentences in English and target language do not match for entry id {}".format(entry[key]))
            continue
        
        formatting_idxs = entry["formatting_idxs"]
        
        content_sentence_idxs = [j for j in range(len(en_sentences)) if j not in formatting_idxs]
        
        n_csw = max(1, int(len(content_sentence_idxs) * p))
        
        csw_sentence_idxs = random.sample(content_sentence_idxs, n_csw)
        
        csw_sentences = []
        for j in range(len(en_sentences)):
            if j in csw_sentence_idxs:
                csw_sentences.append(tgt_lang_sentences[j])
            else:
                csw_sentences.append(en_sentences[j])
                
        entry["thinking"] = "\n".join(csw_sentences)
        
        csw.append(entry)
                
    print(csw[0])
                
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
        
    csw = Dataset.from_list(csw)
    
    csw = csw.map(preprocess_function, 
                    fn_kwargs={"tgt_language": language, 
                               "metadata": {"Global MMLU": metadata}, 
                               "prefixes": prefixes_df,
                               "tgt_model": model},
                    features=out_features,
                    remove_columns=csw.column_names,
                    num_proc=8)
    
    print("Filter those examples without valid training tuples")
    
    data = csw.filter(lambda example: example["input"] != "" and example["output"] != "")
    
    print("{} examples remaining after filtering for valid training tuples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    print("Tokenizing dataset using model:", model)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = data.map(tokenization_function, batched=False, fn_kwargs={"tokenizer": tokenizer})
    
    train_eval_test_ids = apply_token_budget(data, max_output_tokens, token_budget)

    print("Splitting dataset into train, val, test sets")
    
    data_dict = split_train_eval_test(data, train_eval_test_ids)
    
    print("Saving processed data to:", data_output_dir)

    save_dataset(data_dict, data_output_dir)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate randomly code-switched reasoning data.")
    parser.add_argument('--input', type=str, required=True, help='Path to the input pre-translated data.')
    parser.add_argument('--p', type=float, required=True, help='Proportion of steps to be translated.')
    parser.add_argument('--exclude', type=str, nargs="+", help='Path to the dataset(s) to exclude for preventing train/test overlap.')
    parser.add_argument('--language', type=str, required=True, help='Language of the dataset.')
    parser.add_argument('--model', type=str, required=True, help='Model to use for tokenization.')
    parser.add_argument('--token_budget', type=int, required=True, help='Token budget for the training set.')
    parser.add_argument('--data_output_dir', type=str, required=True, help='Directory to save the processed data.')
    parser.add_argument('--max_output_tokens', type=int, required=True, help='Maximum number of output tokens per example.')
    
    args = parser.parse_args()

    main(input=args.input, p=args.p, exclude=args.exclude, language=args.language, model=args.model, token_budget=args.token_budget, 
         data_output_dir=args.data_output_dir, max_output_tokens=args.max_output_tokens)
