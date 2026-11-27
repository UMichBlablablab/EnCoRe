# prep4translation.py
# Usage: python scripts/prep4translation.py <input> <output> --target <target_field>
import argparse
import json
import re
import tqdm

def parse_answer(answer_text):
    pattern = r"(.*?)(\\boxed{(?:\\text{)?\(?([A-D])\)?(?:})?}\.?)"
    
    match = re.search(pattern, answer_text, re.DOTALL)
    
    first_part = second_part = ""
    
    if match:
        first_part = match.group(1)
        second_part = match.group(2)
    else:
        pattern = r"(.*?)(\$\\boxed\{[A-D]\})\$"
        
        match = re.search(pattern, answer_text, re.DOTALL)
        
        if match:
            first_part = match.group(1)
            second_part = match.group(2)
        else:
            first_part = second_part = ""
        
    return (first_part, second_part)

def main(input_file, output_file, target_field):
    with open(input_file, "r", encoding="utf8") as in_f, open(output_file, "w", encoding="utf8") as out_f:
        data = [json.loads(line) for line in in_f]
        
        for entry in tqdm.tqdm(data):
            new_entry = entry
            
            answer_parts = parse_answer(entry[target_field])
            
            if answer_parts == ("", ""):
                print(f"Original answer: {entry[target_field]}")
                continue
            
            new_entry["answer_txt2translate"] = answer_parts[0]
            new_entry["answer_box"] = answer_parts[1]
            
            out_f.write(json.dumps(new_entry, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare data for translation")
    parser.add_argument("input", type=str, help="Path to input JSONL file")
    parser.add_argument("output", type=str, help="Path to output JSONL file")
    parser.add_argument("--target", type=str, required=True, help="Target field to prepare for translation")
    args = parser.parse_args()
    
    main(input_file=args.input, output_file=args.output, target_field=args.target)