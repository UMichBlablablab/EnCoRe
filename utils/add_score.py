import json
import sys
from collections import defaultdict

# python add_score.py <input_jsonl> <scores_jsonl> <output_jsonl>

# input_jsonl must have field "id": "{dataset}__{model}__{language}__{sample_id}"
# scores_jsonl must have fields dataset, model, language, id, score
# match scores from scores_jsonl to input_jsonl by dataset, model, language, and sample_id, where sample_id in input_jsonl 
# matches id in scores_jsonl

def main():
    if len(sys.argv) != 4:
        print("Usage: python add_score.py <input_jsonl> <scores_jsonl> <output_jsonl>")
        sys.exit(1)
    
    input_file, scores_file, output_file = sys.argv[1], sys.argv[2], sys.argv[3]
    
    # Load scores into a dictionary for fast lookup
    scores_dict = defaultdict(dict)
    with open(scores_file) as f:
        for line in f:
            entry = json.loads(line)
            key = (entry["dataset"], entry["model"], entry["language"], entry["id"])
            scores_dict[key] = entry["score"]
    
    # Process input and add scores
    with open(input_file) as f_in, open(output_file, 'w') as f_out:
        for line in f_in:
            entry = json.loads(line)
            id_parts = entry["id"].split("__")
            
            if len(id_parts) == 4:
                dataset, model, language, sample_id = id_parts
                key = (dataset, model, language, sample_id)
                
                if key in scores_dict:
                    entry["score"] = scores_dict[key]
            
            json.dump(entry, f_out)
            f_out.write('\n')

if __name__ == "__main__":
    main()