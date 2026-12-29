# Get performance metrics for reasoning evaluation.
# Usage examples (script requires --generations, --output, and --model):
# 1) Run from project root:
#    python scripts/compute_metrics.py --generations /path/to/generations_dir --output /path/to/annotated.jsonl --model deepseek-ai/your-model
#
# 2) Run from the scripts directory:
#    cd scripts
#    python compute_metrics.py --generations ../data/generations --output ../results/annotated.jsonl --model deepseek-ai/your-model
#
# 3) With a virtual environment:
#    source venv/bin/activate
#    python scripts/compute_metrics.py --generations /path/to/generations --output /path/to/annotated.jsonl --model deepseek-ai/your-model
#
# 4) Override Hugging Face cache for this run (optional):
#    HF_HOME=/custom/hf_cache python scripts/compute_metrics.py --generations /path/to/generations --output /path/to/annotated.jsonl --model deepseek-ai/your-model
#
# 5) Get help:
#    python scripts/compute_metrics.py -h

from annotate_accuracy import get_correctness_global_mmlu, get_correctness_global_piqa_nonparallel
from answer_parsing import classify_parse_failure
import argparse
from collections import Counter
from datasets import load_dataset
import json
import math
import os
import numpy as np
import random
import tqdm

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")

CACHE = os.path.expandvars("${HF_HOME}")

GLOBAL_PIQA_DIRNAME = "global-piqa-nonparallel"

def get_answer(content: str, model: str):
    if model.startswith("deepseek-ai") or model in {"Qwen/QwQ-32B", 
                                                    "microsoft/Phi-4-mini-reasoning",
                                                    "microsoft/Phi-4-reasoning",
                                                    "nvidia/Llama-3.1-Nemotron-Nano-8B-v1",
                                                    "Qwen/Qwen3-30B-A3B-Thinking-2507",
                                                    "Qwen/Qwen3-4B-Thinking-2507", "Qwen/Qwen3-8B"}:
        return content.split("</think>")[-1].strip()
    elif model == "ibm-granite/granite-4.0-h-tiny":
        return content.split("<|end_of_role|>")[-1].strip()
    elif model == "openai/gpt-oss-20b":
        return content.split("<|channel|>analysis<|message|>")[-1].strip().split("<|end|>")[0].strip()
    elif model == "meta-llama/Llama-4-Scout-17B-16E-Instruct":
        return content.split("<|eot|>")[0].strip()
    else:
        raise NotImplementedError(f"Model {model} not supported for answer extraction.")


def _is_unparsed(correctness):
    """True for both the None get_correctness_* returns after an exception and the np.nan they
    return for an answer that didn't parse."""
    return correctness is None or (isinstance(correctness, float) and math.isnan(correctness))


def main(generations_path, output_path, model, language):
    entries = []
    
    parsing_errors = 0
    
    if os.path.isdir(generations_path):
        if generations_path.endswith("global-piqa-nonparallel"):
            
            gpiqa_meta = dict()

            gpiqa_meta[language] = dict()
            gpiqa_meta[language]["ds"] = load_dataset("mrlbenchmarks/global-piqa-nonparallel", language)["test"]
            gpiqa_meta[language]["pd"] = gpiqa_meta[language]["ds"].to_pandas()
                        
            for ssspath in tqdm.tqdm(os.listdir(generations_path)):
                if not ssspath.endswith(".json"):
                    print(f"Skipping non-JSON file: {ssspath}")
                    continue
                gen_file = os.path.join(generations_path, ssspath)
                                        
                entry = {"prompt": "",
                        "input": "",
                        "content": "",
                        "dataset": "",
                        "src_lang": "",
                        "tgt_lang": "",
                        "tgt": "",
                        "language": "",
                        "id": ""}
                 
                with open(gen_file, "r") as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON from file {gen_file}: {e}")
                        continue
                                            
                    entry["prompt"] = data["prompt"]
                    entry["input"] = data["input"]
                    raw_content = data["content"]
                    if "Ġ" in raw_content or "Ċ" in raw_content:
                        print(f"Warning: {gen_file} contains raw byte-level BPE markers "
                              f"(likely produced by a lossy tokenizer load); this "
                              f"generation may need to be rerun rather than repaired.")
                    entry["content"] = raw_content.replace("Ġ", " ").replace("Ċ", "\n")
                    entry["dataset"] = data["dataset"]
                    entry["src_lang"] = data["src_lang"]
                    entry["tgt_lang"] = data["tgt_lang"]
                    entry["tgt"] = data["tgt"]
                    entry["instruction_language"] = data.get("instruction_language")
                    
                    entry["id"] = ssspath.replace(".json", "")
                                            
                    if not isinstance(entry["dataset"], str) and isinstance(entry["dataset"], list):
                        print("Warning: dataset field is a list, taking the first element.")
                        
                        unique_datasets = set(entry["dataset"])
                        
                        print(f"Unique datasets found in list: {unique_datasets}")
                        
                        entry["dataset"] = entry["dataset"][0]
                    if not isinstance(entry["tgt"], str) and isinstance(entry["tgt"], list):
                        print("Warning: tgt field is a list, taking the first element.")
                        
                        unique_tgts = len(set(entry["tgt"]))
                        
                        print(f"Unique tgts found in list: {unique_tgts}")
                        
                        entry["tgt"] = entry["tgt"][0]
                    if not isinstance(entry["tgt_lang"], str) and isinstance(entry["tgt_lang"], list):
                        print("Warning: tgt_lang field is a list, taking the first element.")
                        
                        unique_tgt_langs = set(entry["tgt_lang"])
                        
                        print(f"Unique tgt_langs found in list: {unique_tgt_langs}")
                        
                        entry["tgt_lang"] = entry["tgt_lang"][0]
                    if not isinstance(entry["src_lang"], str) and isinstance(entry["src_lang"], list):
                        print("Warning: src_lang field is a list, taking the first element.")
                        
                        unique_src_langs = set(entry["src_lang"])
                        
                        print(f"Unique src_langs found in list: {unique_src_langs}")
                        
                        entry["src_lang"] = entry["src_lang"][0]
                            
                                            
                    entry["language"] = entry["src_lang"]
                                        
                    entry["answer"] = get_answer(entry["content"], model)
                            
                if entry["dataset"] == "Global PIQA Nonparallel":
                    try:
                        meta_matches = gpiqa_meta[entry["language"]]["pd"].loc[gpiqa_meta[entry["language"]]["pd"]["example_id"] == entry["id"],
                                                    "label"]
                        
                        if len(meta_matches) > 1:
                            print(f"Warning: multiple matches found for example_id {entry['id']}, taking the first one.")
                            
                        entry["reference"] = meta_matches.iloc[0].item()
                        entry["solution0"] = gpiqa_meta[entry["language"]]["pd"].loc[gpiqa_meta[entry["language"]]["pd"]["example_id"] == entry["id"],
                                                        "solution0"].iloc[0]
                        entry["solution1"] = gpiqa_meta[entry["language"]]["pd"].loc[gpiqa_meta[entry["language"]]["pd"]["example_id"] == entry["id"],
                                                        "solution1"].iloc[0]
                    except IndexError:
                        print(f"Error: example_id {entry['id']} out of range for language {entry['language']}.")
                        
                        entry["reference"] = ""
                        entry["solution0"] = ""
                        entry["solution1"] = ""
                        
                        continue
                    try:
                        correctness = get_correctness_global_piqa_nonparallel(entry)
                        entry["correct"] = correctness
                        if _is_unparsed(correctness):
                            entry["parse_failure"] = classify_parse_failure(entry["content"], entry["answer"], model)
                    except Exception as e:
                        print(f"Error computing correctness for entry {entry['id']}: {e}")
                        print(f"Parsed answer: {entry['answer']}, Reference answer: {entry['reference']}")

                        entry["correct"] = None

                        parsing_errors += 1
                else:
                    raise NotImplementedError(f"Dataset {entry['dataset']} not supported for metric computation.")

                entries.append(entry)
        else:
            
            gmmlu_meta = dict()

            gmmlu_meta[language] = dict()
            gmmlu_meta[language]["ds"] = load_dataset("CohereLabs/Global-MMLU", language)["test"]
            gmmlu_meta[language]["pd"] = gmmlu_meta[language]["ds"].to_pandas()

            for subpath in os.listdir(generations_path):
                if subpath.startswith(GLOBAL_PIQA_DIRNAME):
                    continue
                if os.path.isdir(os.path.join(generations_path, subpath)):
                    for subsubpath in os.listdir(os.path.join(generations_path, subpath)):
                        if subsubpath.startswith(GLOBAL_PIQA_DIRNAME):
                            continue
                        if os.path.isdir(os.path.join(generations_path, subpath, subsubpath)):
                            for ssspath in os.listdir(os.path.join(generations_path, subpath, subsubpath)):
                                gen_file = os.path.join(generations_path, subpath, subsubpath, ssspath)
                                
                                entry = {"prompt": "",
                                        "input": "",
                                        "content": "",
                                        "dataset": "",
                                        "src_lang": "",
                                        "tgt_lang": "",
                                        "tgt": "",
                                        "language": "",
                                        "id": ""}
                                
                                with open(gen_file, "r") as f:
                                    try:
                                        data = json.load(f)
                                    except json.JSONDecodeError as e:
                                        print(f"Error decoding JSON from file {gen_file}: {e}")
                                        continue
                                    
                                    entry["prompt"] = data["prompt"]
                                    entry["input"] = data["input"]
                                    entry["content"] = data["content"]
                                    entry["dataset"] = data["dataset"]
                                    entry["src_lang"] = data["src_lang"]
                                    entry["tgt_lang"] = data["tgt_lang"]
                                    entry["tgt"] = data["tgt"]
                                    
                                    if entry["dataset"] == "mmluprox":
                                        entry["id"] = gen_file.split("_")[-1].split(".json")[0]
                                    elif entry["dataset"] == "Global MMLU":
                                        parts = gen_file.split(".json")[0]
                                        parts = parts.split("/")
                                        
                                        if len(parts) >= 3:
                                            sample_id = os.path.join(parts[-3], parts[-2], parts[-1])
                                            sample_id = sample_id.replace(".json", "")
                                            
                                            entry["id"] = sample_id

                                        else:
                                            print(f"Unexpected id format for Global MMLU: {entry['id']}")
                                            parsing_errors += 1
                                            continue
                                    else:
                                        raise NotImplementedError(f"Dataset {entry['dataset']} not supported for id extraction.")
                                    
                                    if not isinstance(entry["dataset"], str) and isinstance(entry["dataset"], list):
                                        print("Warning: dataset field is a list, taking the first element.")
                                        
                                        unique_datasets = set(entry["dataset"])
                                        
                                        print(f"Unique datasets found in list: {unique_datasets}")
                                        
                                        entry["dataset"] = entry["dataset"][0]
                                    if not isinstance(entry["tgt"], str) and isinstance(entry["tgt"], list):
                                        print("Warning: tgt field is a list, taking the first element.")
                                        
                                        unique_tgts = len(set(entry["tgt"]))
                                        
                                        print(f"Unique tgts found in list: {unique_tgts}")
                                        
                                        entry["tgt"] = entry["tgt"][0]
                                    if not isinstance(entry["tgt_lang"], str) and isinstance(entry["tgt_lang"], list):
                                        print("Warning: tgt_lang field is a list, taking the first element.")
                                        
                                        unique_tgt_langs = set(entry["tgt_lang"])
                                        
                                        print(f"Unique tgt_langs found in list: {unique_tgt_langs}")
                                        
                                        entry["tgt_lang"] = entry["tgt_lang"][0]
                                    if not isinstance(entry["src_lang"], str) and isinstance(entry["src_lang"], list):
                                        print("Warning: src_lang field is a list, taking the first element.")
                                        
                                        unique_src_langs = set(entry["src_lang"])
                                        
                                        print(f"Unique src_langs found in list: {unique_src_langs}")
                                        
                                        entry["src_lang"] = entry["src_lang"][0]
                                        
                                    
                                    entry["language"] = entry["src_lang"]
                                
                                entry["answer"] = get_answer(entry["content"], model)
                                
                                if entry["dataset"] == "Global MMLU":
                                    try:
                                        meta_matches = gmmlu_meta[entry["language"]]["pd"].loc[gmmlu_meta[entry["language"]]["pd"]["sample_id"] == entry["id"],
                                                                                            "answer"]
                                        
                                        if len(meta_matches) > 1:
                                            print(f"Warning: multiple matches found for sample_id {entry['id']}, taking the first one.")
                                            
                                        entry["reference"] = meta_matches.iloc[0]
                                        entry["option_a"] = gmmlu_meta[entry["language"]]["pd"].loc[gmmlu_meta[entry["language"]]["pd"]["sample_id"] == entry["id"],
                                                                                            "option_a"].iloc[0]
                                        entry["option_b"] = gmmlu_meta[entry["language"]]["pd"].loc[gmmlu_meta[entry["language"]]["pd"]["sample_id"] == entry["id"],
                                                                                                "option_b"].iloc[0]
                                        entry["option_c"] = gmmlu_meta[entry["language"]]["pd"].loc[gmmlu_meta[entry["language"]]["pd"]["sample_id"] == entry["id"],
                                                                                                "option_c"].iloc[0]
                                        entry["option_d"] = gmmlu_meta[entry["language"]]["pd"].loc[gmmlu_meta[entry["language"]]["pd"]["sample_id"] == entry["id"],
                                                                                                "option_d"].iloc[0]
                                    except IndexError:
                                        print(f"Error: sample_id {entry['id']} out of range for language {entry['language']}.")
                                        
                                        entry["reference"] = ""
                                        entry["option_a"] = ""
                                        entry["option_b"] = ""
                                        entry["option_c"] = ""
                                        entry["option_d"] = ""
                                        
                                        continue
                                    
                                    try:
                                        correctness = get_correctness_global_mmlu(entry)
                                        entry["correct"] = correctness
                                        if _is_unparsed(correctness):
                                            entry["parse_failure"] = classify_parse_failure(
                                                entry["content"], entry["answer"], model)
                                    except Exception as e:
                                        print(f"Error computing correctness for entry {entry['id']}: {e}")
                                        print(f"Parsed answer: {entry['answer']}, Reference answer: {entry['reference']}")

                                        entry["correct"] = None

                                        parsing_errors += 1
                                else:
                                    raise NotImplementedError(f"Dataset {entry['dataset']} not supported for metric computation.")

                                entries.append(entry)
    else:
        print(f"Error: generations path {generations_path} is not a directory.")
            
    print(f"Loaded {len(entries)} entries from {generations_path}")
    print(f"Parsing errors encountered: {parsing_errors}")
    
    sample_size = min(10, len(entries))
    
    correct_samples = [e for e in entries if e["correct"] is True]
    incorrect_samples = [e for e in entries if e["correct"] is False]
    
    print(f"\nSample of correct entries ({min(len(correct_samples), sample_size)} shown):")
    
    for e in random.sample(correct_samples, min(len(correct_samples), sample_size)):
        print(f"QID: {e['id']}, Language: {e['language']}, Prompt: {e['prompt']}, Answer: {e['answer']}, Reference: {e['reference']}")
    
    print(f"\nSample of incorrect entries ({min(len(incorrect_samples), sample_size)} shown):")
    
    for e in random.sample(incorrect_samples, min(len(incorrect_samples), sample_size)):
        print(f"QID: {e['id']}, Language: {e['language']}, Prompt: {e['prompt']}, Answer: {e['answer']}, Reference: {e['reference']}")
            
    print(f"Computing metrics")
    
    num_correct = 0
    num_null = 0
    unparsed_causes = Counter()
    for e in entries:
        num_correct += e["correct"] is True
        if _is_unparsed(e["correct"]):
            num_null += 1
            unparsed_causes[e.get("parse_failure", "no_marker")] += 1

    acc = num_correct / len(entries)
    num_parsed = len(entries) - num_null
    acc_unparsed_excluded = num_correct / num_parsed if num_parsed else float("nan")

    print(f"Evaluation report:")
    print(f"Accuracy (null entries counted as incorrect): {acc:.4f}")
    print(f"Accuracy (unparsed excluded): {acc_unparsed_excluded:.4f}")
    print(f"Total entries: {len(entries)}")
    print(f"Correct entries: {num_correct}")
    print(f"Incorrect entries (excluding null): {len(entries) - num_correct - num_null}")
    print(f"Unparsed answers: {num_null}")
    print(f"Unparsed by cause: " + " ".join(f"{cause}={count}" for cause, count in sorted(unparsed_causes.items())))
    print(f"Null entries: {num_null}")
    
    with open(output_path, "w") as f_out:
        for entry in entries:
            f_out.write(json.dumps(entry) + "\n")

    
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=str, required=True, help="Path to directory with model generations.")
    parser.add_argument("--output", type=str, required=True, help="Path to output JSONL file with annotated generations.")
    parser.add_argument("--model", type=str, required=True, help="Model name for answer extraction.")
    parser.add_argument("--language", type=str, required=True, help="Target language code (e.g., 'sw' for Swahili).")
    args = parser.parse_args()
    
    main(args.generations, args.output, args.model, args.language)
