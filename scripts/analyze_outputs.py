# analyze_outputs.py

"""
Usage: 
python scripts/analyze_outputs.py \
    --fluency_ratings <path>
"""
import argparse
from datasets import load_dataset
import json
import os
from pathlib import Path
import tqdm

def load_jsonl(path) -> list:
    with open(path, 'r') as f:
        data = [json.loads(line) for line in f]
        
        return data

def compute_mean_fluency(ratings):
    scores = []
    invalid = 0
    for rating in ratings:
        if str(rating["content"]) in {"1", "2", "3"}:
            scores.append(int(rating["content"]))
        else:
            print(f"Invalid rating found: {rating['content']}")
            invalid += 1
    if invalid > 0:
        print(f"Total invalid ratings: {invalid}")
            
    return sum(scores) / len(scores) if scores else 0

def compute_mean_accuracy(ratings):
    scores = []
    invalid = 0
    for rating in ratings:
        if str(rating["content"]) in {"1", "2", "3"}:
            scores.append(int(rating["content"]))
        else:
            print(f"Invalid rating found: {rating['content']}")
            invalid += 1
    if invalid > 0:
        print(f"Total invalid ratings: {invalid}")
            
    return sum(scores) / len(scores) if scores else 0

def gather_gmmlu(inpath: str, language: str) -> list:
    ds = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    data_list = []
    
    for subject in tqdm.tqdm(os.listdir(inpath), 
                                desc="Gathering Global MMLU data from {}".format(inpath)):
        test_dir = os.path.join(inpath, subject, "test")
        
        if not os.path.isdir(test_dir):
            # nothing to do for this subject
            continue

        for filename in tqdm.tqdm(os.listdir(test_dir), desc=f"files in {subject}/test"):
            data2write = dict()                
            
            if not filename.endswith(".json"):
                continue
            
            filepath = os.path.join(test_dir, filename)
            
            try:
                with open(filepath, "r", encoding="utf8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"Warning: failed to read {filepath}: {e}")
                continue

            data2write["prompt"] = data.get("prompt", "")
            data2write["content"] = data["content"]
            data2write["sample_id"] = os.path.join(subject, "test", os.path.splitext(filename)[0])

            matches = ds.loc[ds["sample_id"] == data2write["sample_id"]]
            
            if matches.empty:
                print(f"Warning: metadata row not found for sample_id {data2write['sample_id']}")
                continue
            
            metadata = matches.iloc[0]

            data2write["language"] = language
            data2write["subject"] = subject
            data2write["subject_category"] = metadata.get("subject_category", "")
            data2write["option_a"] = metadata.get("option_a", "")
            data2write["option_b"] = metadata.get("option_b", "")
            data2write["option_c"] = metadata.get("option_c", "")
            data2write["option_d"] = metadata.get("option_d", "")
            data2write["answer"] = metadata.get("answer", "")
            data2write["time_sensitive"] = str(metadata.get("time_sensitive", ""))
            data2write["culture"] = metadata.get("culture", "")
            data2write["region"] = metadata.get("region", "")
            data2write["country"] = metadata.get("country", "")
            data2write["cultural_sensitivity_label"] = metadata.get("cultural_sensitivity_label", "")
            data2write["is_annotated"] = str(metadata.get("is_annotated", ""))
            
            data_list.append(data2write)
                
    return data_list

def main(fluency_ratings_path, acc_ratings_path, language):
    if fluency_ratings_path is not None:
        fluency_ratings = gather_gmmlu(fluency_ratings_path, language)
        
        mean_fluency = compute_mean_fluency(fluency_ratings)
        print(f"Mean Fluency Rating: {mean_fluency:.2f}")

    if acc_ratings_path is not None:
        acc_ratings = gather_gmmlu(acc_ratings_path, language)
        
        mean_acc = compute_mean_accuracy(acc_ratings)
        print(f"Mean Accuracy Rating: {mean_acc:.2f}")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--fluency_ratings', type=str, required=False, help='Path to fluency ratings directory')
    parser.add_argument('--acc_ratings', type=str, required=False, help='Path to accuracy ratings directory')
    parser.add_argument('--language', type=str, required=True, help='Language of the fluency ratings')
    args = parser.parse_args()
    main(args.fluency_ratings, args.acc_ratings, args.language)