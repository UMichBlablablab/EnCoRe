# show_dataset.py
# Usage: python scripts/show_dataset.py <path2dataset> <n>
import argparse
from datasets import load_from_disk
import json
import random
def main(dataset_path, n):
    if not dataset_path.endswith(".jsonl"):
        dataset = load_from_disk(dataset_path)
        
        print("{} samples loaded from {}".format(len(dataset), dataset_path))
        
        dataset = dataset.shuffle()
        
        sample = dataset.select(range(n))

        for i, example in enumerate(sample):
            print(f"Example {i}:")
            
            if "id" in example:
                print("Sample ID:\n", example["id"])
            elif "sample_id" in example:
                print("Sample ID:\n", example["sample_id"])
                
            print()
            
            if "src" in example:
                print("Prompt:\n", example["src"])
            else:
                if "instruction" in example:
                    print("Prompt:\n", example["instruction"])
                    
                print()
                
                if "input" in example:
                    print("Query:\n", example["input"])
                    
            print()
            
            if "output" in example:
                print("Response:\n", example["output"])
            
            print()
            
            if "tgt" in example:
                print("Answer:\n", example["tgt"])
            elif "answer" in example:
                print("Answer:\n", example["answer"])
                
            print("\n" + "="*40 + "\n")
    elif dataset_path.endswith(".jsonl"):
        lines = open(dataset_path, "r").readlines()
        print("{} samples loaded from {}".format(len(lines), dataset_path))
        
        lines2show = random.sample(lines, n)
        
        for i, line in enumerate(lines2show):
            print(f"Example {i}:")
            
            data = json.loads(line)
            if "id" in data:
                print("Sample ID:\n", data["id"])
            elif "sample_id" in data:
                print("Sample ID:\n", data["sample_id"])
                
            print()
            
            if "uncollapsed" in data:
                print("Uncollapsed:\n", data["uncollapsed"])
                
                print()
                
            if "thinking" in data:
                print("Thinking: ", data.get("thinking", "N/A"))
                
                print()
            
            if "answer" in data:
                print("Answer:\n", data["answer"])
                
            if "improved_mt_txt" in data:
                print("Improved MT:\n", data["improved_mt_txt"])
                
                print()
                
            if "translation" in data:
                print("Translation: ", data["translation"])
                
                print()
            
            if "lids" in data:
                print("LID: ", data.get("lids", "N/A"))
                
                print()
            
            if "prompt" in data:
                print("Prompt:\n", data.get("prompt", "N/A"))
                
                print()
                
            if "input" in data:
                print("Input:\n", data.get("input", "N/A"))
                
                print()
                
            if "lid_prompt" in data:
                print("LID Prompt:\n", data.get("lid_prompt", "N/A"))
                
                print()
                
            if "lid_output" in data:
                print("LID Output:\n", data.get("lid_output", "N/A"))
                
                print()
            
            print("\n" + "="*40 + "\n")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show examples from a dataset")
    parser.add_argument("dataset_path", type=str, help="Path to the dataset")
    parser.add_argument("n", type=int, help="Number of examples to show")
    args = parser.parse_args()

    main(args.dataset_path, args.n)