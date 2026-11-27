# stitch_answers.py
# Usage: python scripts/stitch_answers.py <input> <output>
import argparse
import json

def main(input, output, f1, f2):
    with open(input, "r", encoding="utf8") as in_f, open(output, "w", encoding="utf8") as out_f:
        data = [json.loads(line) for line in in_f]
        
        for entry in data:
            translated_text = entry.get(f1, "")
            answer_box = entry.get(f2, "")
            
            if translated_text and answer_box:
                stitched_answer = translated_text + answer_box
                entry["answer"] = stitched_answer
            else:
                print(f"Missing parts for entry: {entry}")
            
            out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch translated answers back together")
    parser.add_argument("input", type=str, help="Path to input JSONL file with translated parts")
    parser.add_argument("output", type=str, help="Path to output JSONL file with stitched answers")
    parser.add_argument("--f1", type=str, help="Field name for the first part (e.g.: translation)")
    parser.add_argument("--f2", type=str, help="Field name for the second part (e.g.: answer_box)")
    args = parser.parse_args()
    
    main(input=args.input, output=args.output, f1=args.f1, f2=args.f2)