# correct_translations.py
# Usage: python scripts/correct_translations.py <input_jsonl> <output_jsonl> --language <language_code>
# input_jsonl should have these fields: model, dataset, language, input, prompt, formatted_steps, id, step_id, thinking, answer, 
# score, translation
import annotate_accuracy
import argparse
import datasets
import json
import tqdm

def main(input, output, language):
    meta = datasets.load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()

    with open(input, 'r', encoding='utf-8') as infile, open(output, 'w', encoding='utf-8') as outfile:
        for line in tqdm.tqdm(infile):
            data = json.loads(line)
            
            meta_matches = meta.loc[meta["sample_id"] == data["id"], "answer"]
                                    
            if len(meta_matches) > 1:
                print(f"Warning: multiple matches found for sample_id {data['id']}, taking the first one.")
            elif len(meta_matches) == 0:
                print(f"Warning: no matches found for sample_id {data['id']}, skipping.")
                continue
                
            data["reference"] = meta_matches.iloc[0]
            data["option_a"] = meta.loc[meta["sample_id"] == data["id"], "option_a"].iloc[0]
            data["option_b"] = meta.loc[meta["sample_id"] == data["id"], "option_b"].iloc[0]
            data["option_c"] = meta.loc[meta["sample_id"] == data["id"], "option_c"].iloc[0]
            data["option_d"] = meta.loc[meta["sample_id"] == data["id"], "option_d"].iloc[0]
                                                                        
            # Perform correction logic here
            correct = annotate_accuracy.get_correctness_global_mmlu(data)
            
            if correct:
                outfile.write(json.dumps(data) + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score translations in a JSONL file.")
    parser.add_argument("input_jsonl", type=str, help="Path to the input JSONL file.")
    parser.add_argument("output_jsonl", type=str, help="Path to the output JSONL file.")
    parser.add_argument("--language", type=str, required=True, help="Language code for metadata loading.")
    args = parser.parse_args()
    
    main(args.input_jsonl, args.output_jsonl, args.language)