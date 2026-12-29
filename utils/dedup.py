import argparse
import json

def main(input_jsonl, output_jsonl, key):
    seen = set()
    with open(input_jsonl, "r") as infile, open(output_jsonl, "w") as outfile:
        
        for line in infile:
            obj = json.loads(line)
            value = obj.get(key)
            if value not in seen:
                seen.add(value)
                outfile.write(json.dumps(obj) + "\n")
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate entries in a JSONL file based on a specified key")
    parser.add_argument("--input_jsonl", type=str, required=True, help="Path to input JSONL file")
    parser.add_argument("--output_jsonl", type=str, required=True, help="Path to output JSONL file with deduplicated entries")
    parser.add_argument("--key", type=str, required=True, help="Key in JSON objects to use for deduplication")
    args = parser.parse_args()
    main(args.input_jsonl, args.output_jsonl, args.key)
