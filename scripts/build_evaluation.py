import argparse
from datasets import load_dataset, load_from_disk, Dataset
from global_mmlu_pilot import construct_prompt as construct_prompt_gmmlu, PREFIXES
import pandas as pd
import os
from utils import filter_ids

REASONING_SUBS = ["abstract_algebra", 
                  "business_ethics",
                  "college_biology",
                  "college_chemistry",
                  "college_computer_science",
                  "college_mathematics",
                  "college_medicine",
                  "college_physics",
                  "computer_security",
                  "conceptual_physics",
                  "econometrics",
                  "electrical_engineering",
                  "elementary_mathematics",
                  "formal_logic",
                  "high_school_biology",
                  "high_school_chemistry",
                  "high_school_computer_science",
                  "high_school_european_history",
                  "high_school_mathematics",
                  "high_school_physics",
                  "high_school_statistics",
                  "high_school_us_history",
                  "high_school_world_history",
                  "jurisprudence",
                  "logical_fallacies",
                  "machine_learning",
                  "moral_scenarios",
                  "professional_accounting",
                  "professional_law",
                  "professional_medicine",
                  "professional_psychology",]

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")


def construct_prompt_codemixqa(example):
    example["prompt"] = example["problem"]
    
    return example

def add_language(example, language):
    example["src_lang"] = language
    example["tgt_lang"] = language
    
    return example

def add_dataset(example, dataset):
    example["dataset"] = dataset
    return example

def filter_reasoning(example) -> bool:
    if "requires_reasoning" in example:
        return example["requires_reasoning"]
    
    if example["subject"] is None or example["question"] is None \
        or example["option_a"] is None or example["option_b"] is None \
        or example["option_c"] is None or example["option_d"] is None:
        return False
    
    if example["subject"] in REASONING_SUBS:
        return True
    
    if "=" in example["question"]:
        return True
    
    if "=" in example["option_a"]:
        return True
    
    if "=" in example["option_b"]:
        return True
    
    if "=" in example["option_c"]:
        return True
    
    if "=" in example["option_d"]:
        return True
    
    return False

def main(language: str, n: int, p: float, outpath: str, include_path: str, exclude_path: str, dataset: str, method: str):
    ids_to_use = set()
    
    if include_path is not None:
        ids_ds = load_from_disk(include_path)
        ids_to_use = set(ids_ds["id"])
        print("Loaded {} IDs from {}".format(len(ids_to_use), include_path))
    elif n is None:
        raise ValueError("Either n or ids_path must be provided.")
    
    if dataset == "Global-MMLU":
        gmmlu = load_dataset("CohereLabs/Global-MMLU", language)["test"]
        
        print("Loaded {} samples from Global MMLU in language: {}".format(len(gmmlu), language))
        
        gmmlu = filter_ids(gmmlu, exclude_path)
        
        gmmlu = Dataset.from_list(gmmlu)
        
        gmmlu = gmmlu.filter(filter_reasoning)
        
        print("Filtered to {} reasoning samples".format(len(gmmlu)))
        
        if include_path is not None:
            gmmlu = gmmlu.filter(lambda example: example["sample_id"] in ids_to_use)
            print("Filtered to {} samples using provided IDs".format(len(gmmlu)))
        else:
            if n is not None:
                gmmlu = gmmlu.shuffle(seed=42).select(range(n))
            elif p is not None:
                n_samples = int(len(gmmlu) * p)
                gmmlu = gmmlu.shuffle(seed=42).select(range(n_samples))
                print("Selected {} samples ({:.2f}%)".format(len(gmmlu), p*100))
            else:
                raise ValueError("Either n or p must be provided if include_path is not given.")
        
        with open(os.path.expanduser(PREFIXES), "r") as f:
            prefixes_df = pd.read_csv(f)
            print(prefixes_df.head())
                
        eval_dataset = gmmlu.map(construct_prompt_gmmlu, fn_kwargs={"language": language,
                                                            "prefixes_df": prefixes_df})
        
        # evaluate_reasoning.py expects the following fields:
        # src, id, dataset, src_lang, tgt_lang, tgt
        eval_dataset = eval_dataset.rename_column("prompt", "src")
        eval_dataset = eval_dataset.rename_column("sample_id", "id")
        eval_dataset = eval_dataset.rename_column("answer", "tgt")
        eval_dataset = eval_dataset.map(add_language, fn_kwargs={"language": language})
        eval_dataset = eval_dataset.map(add_dataset, fn_kwargs={"dataset": "Global MMLU"})
        
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        eval_dataset.save_to_disk(outpath)
        print(f"Saved evaluation dataset with {len(eval_dataset)} samples to {outpath}")
    elif dataset == "codemixqa":
        cmqa = load_dataset("gentaiscool/codemixqa")["test"] 
        
        cmqa = cmqa.filter(lambda example: example["language"] == language)
        
        print("Loaded {} samples from CodeMixQA in language: {}".format(len(cmqa), language))
        
        cmqa = filter_ids(cmqa, exclude_path)
        
        cmqa = cmqa.filter(filter_reasoning)
        
        print("Filtered to {} reasoning samples".format(len(cmqa)))
        
        if include_path is not None:
            cmqa = cmqa.filter(lambda example: example["sample_id"] in ids_to_use)
            print("Filtered to {} samples using provided IDs".format(len(cmqa)))
   
        cmqa = cmqa.filter(lambda example: example["method"] == method)
        
        if len(cmqa) == 0:
            raise ValueError(f"No samples found for method: {method}")
        else:
            print(f"Filtered to {len(cmqa)} samples using method: {method}")

        if n is not None:
            cmqa = cmqa.shuffle(seed=42).select(range(n))
        elif p is not None: 
            n_samples = int(len(cmqa) * p)
            cmqa = cmqa.shuffle(seed=42).select(range(n_samples))
            print("Selected {} samples ({:.2f}%)".format(len(cmqa), p*100))
        else:
            raise ValueError("Either n or p must be provided if include_path is not given.")
        
        eval_dataset = cmqa.map(construct_prompt_codemixqa)
        
        # evaluate_reasoning.py expects the following fields:
        # src, id, dataset, src_lang, tgt_lang, tgt
        eval_dataset = eval_dataset.rename_column("prompt", "src")
        eval_dataset = eval_dataset.rename_column("answer", "tgt")
        eval_dataset = eval_dataset.map(add_language, fn_kwargs={"language": language})
        eval_dataset = eval_dataset.map(add_dataset, fn_kwargs={"dataset": "CodeMixQA"})
        
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        eval_dataset.save_to_disk(outpath)
        print(f"Saved evaluation dataset with {len(eval_dataset)} samples to {outpath}")
        
if __name__ == "__main__":
    print("Example usage:")
    print("python build_evaluation.py --language en --n 100 --p 0.5 --outpath ./output --include ./include_path --exclude ./exclude_path --dataset Global-MMLU --method some_method")
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', type=str, required=True, help='Language for the evaluation dataset. Choices for CodeMixQA: \'Bengali\', \'Urdu\', \'Hindi\', \'Italian\', \'Japanese\', \'Marathi\', \'Spanish\', \'Indonesian\', \'Korean\', \'Simplified Chinese\', \'French\', \'Toba Batak\', \'Bengali transliterate\', \'Hindi transliterate\', \'Marathi transliterate\', \'Urdu transliterate\'')
    parser.add_argument('--n', type=int, required=False, help='Number of samples to include in the evaluation dataset')
    parser.add_argument('--p', type=float, required=False, help='Proportion of samples to include in the evaluation dataset')
    parser.add_argument('--outpath', type=str, required=True, help='Output path to save the evaluation dataset')
    parser.add_argument('--include', type=str, required=False, help='Path to Huggingface dataset with matching sample_ids to include')
    parser.add_argument('--exclude', type=str, required=False, help='Path to Huggingface dataset with matching sample_ids to exclude')
    parser.add_argument('--dataset', type=str, required=True, help='Dataset to build evaluation from')
    parser.add_argument('--method', type=str, required=False, help='Method for CodeMixQA dataset')
    args = parser.parse_args()
    
    main(args.language, args.n, args.p, args.outpath, args.include, args.exclude, args.dataset, args.method)