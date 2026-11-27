# count_csw.py
# Usage: python scripts/count_csw.py <input> <output>

import argparse
import filter_csw
import json

def main(input_path, output_path):
    data = []
    
    with open(input_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    
    print("Loaded {} entries".format(len(data)))
    
    csw = filter_csw.filter_csw(data)
    
    print("Found {} code-switched entries".format(len(csw)))
    print("CSW rate: {:.2f}%".format(100 * len(csw) / len(data)))
    
    with open(output_path, 'w') as f:
        for entry in csw:
            json.dump(entry, f)
            f.write("\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count CSW entries in the input file.")
    parser.add_argument("input", type=str, help="Path to the input file containing CSW entries.")
    parser.add_argument("output", type=str, help="Path to the output file to write results.")
    args = parser.parse_args()
    
    main(args.input, args.output)