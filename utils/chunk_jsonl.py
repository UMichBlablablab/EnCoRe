# Usage: python utils/chunk_jsonl.py --input_jsonl <input> --output_prefix <output> --chunk_size <size>

import argparse

def main(input_jsonl, output_prefix, chunk_size):
    with open(input_jsonl, "r", encoding="utf8") as in_f:
        chunk_index = 0
        current_chunk = []
        
        for line in in_f:
            current_chunk.append(line)
            
            if len(current_chunk) >= chunk_size:
                output_path = f"{output_prefix}_part{chunk_index}.jsonl"
                with open(output_path, "w", encoding="utf8") as out_f:
                    out_f.writelines(current_chunk)
                print(f"Saved {len(current_chunk)} entries to {output_path}")
                chunk_index += 1
                current_chunk = []
        
        # Save any remaining entries in the last chunk
        if current_chunk:
            output_path = f"{output_prefix}_part{chunk_index}.jsonl"
            with open(output_path, "w", encoding="utf8") as out_f:
                out_f.writelines(current_chunk)
            print(f"Saved {len(current_chunk)} entries to {output_path}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk a large JSONL file into smaller files with a specified number of entries each.")
    parser.add_argument("--input_jsonl", type=str, required=True, help="Path to the input JSONL file.")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output chunk files. Each chunk will be saved as {output_prefix}_part{chunk_index}.jsonl")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Number of entries per chunk file.")
    args = parser.parse_args()
    
    main(input_jsonl=args.input_jsonl, output_prefix=args.output_prefix, chunk_size=args.chunk_size)