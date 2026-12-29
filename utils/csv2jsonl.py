# CSV fields: prompt language,source file,sample id,cot,lid,csw Target JSONL fields: prompt,
# thinking, input, answer, content, dataset, src_lang, tgt_lang, tgt, language, id, reference,
# score
import argparse
import csv
import json

def main(input, output, languages=None):
    with open(input, "r", encoding="utf-8") as f_in, open(output, "w", encoding="utf-8") as f_out:
        reader = csv.reader(f_in)
        for fields in reader:
            
            if languages and fields[0] not in languages:
                continue

            json_record = {
                "prompt": "",
                "thinking": fields[3],
                "input": "",
                "answer": "",
                "content": "",
                "dataset": "Global MMLU",
                "src_lang": fields[0],
                "tgt_lang": fields[0],
                "tgt": fields[4],
                "language": fields[0],
                "id": fields[2],
                "reference": "",
                "score": ""
            }
            f_out.write(json.dumps(json_record) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=str, help="Path to input CSV file")
    parser.add_argument("output", type=str, help="Path to output JSONL file")
    parser.add_argument("--languages", type=str, nargs="*", help="Language subset to filter for")
    args = parser.parse_args()
    main(args.input, args.output, args.languages)
