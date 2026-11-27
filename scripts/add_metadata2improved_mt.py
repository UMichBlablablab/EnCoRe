# Usage: python scripts/add_metadata2improved_mt.py <mt-output> <meta> <output>
"""
Fields in improved MT output:
{
    "sample_id": "professional_law/test/1394",
    "original_txt": "...",
    "mt_txt": "...",
    "improved_mt_txt": "..."
}

Additional metadata to add:
{
    "model": "Qwen3-Next-80B-A3B-Thinking",
    "dataset": "Global MMLU",
    "language": "en",
    "input": "...",
    "prompt": "",
    "formatted_steps": [...],
    "id": "conceptual_physics/test/72",
    "step_id": [...],
    "thinking": "...",
    "answer": "...",
    "score": true,
    "sentences": [...],
    "formatting": [...],
    "formatting_idxs": [...],
    "translation": "..."
}
"""
import argparse
import json
import tqdm

def main(input, metadata, output):

    # Load metadata into dict keyed by id
    meta = {}
    with open(metadata) as f:
        for line in tqdm.tqdm(f, desc="Loading metadata"):
            row = json.loads(line)
            meta[row["id"]] = row

    print(f"Loaded {len(meta)} metadata rows", flush=True)

    with open(input) as f_in, open(output, "w") as f_out:
        for line in tqdm.tqdm(f_in, desc="Merging metadata"):
            row = json.loads(line)

            m = meta.get(row["sample_id"])
            if m is None:
                continue

            merged = {**row, **m}
            merged.pop("id", None)

            f_out.write(json.dumps(merged) + "\n")

    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add metadata to improved MT output")
    parser.add_argument("input", type=str, help="Path to improved MT output JSONL file")
    parser.add_argument("metadata", type=str, help="Path to metadata JSONL file")
    parser.add_argument("output", type=str, help="Path to output JSONL file with added metadata")
    args = parser.parse_args()
    
    main(args.input, args.metadata, args.output)