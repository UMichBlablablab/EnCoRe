# gather_csw.py
# Usage: python scripts/gather_csw.py <input_lid> <input_demos> <output>
import argparse
import json

def main(input_lid, input_demos, output):
    lid_data = []
    
    with open(input_lid, 'r') as f:
        lid_data = [json.loads(line) for line in f]
        
    print(f"Loaded {len(lid_data)} LID entries")
    
    demos_data = []
    with open(input_demos, 'r') as f:
        demos_data = [json.loads(line) for line in f]
        
    print(f"Loaded {len(demos_data)} demo entries")
    
    csw_samples = []
    for lid_entry in lid_data:
        csw_samples.append(lid_entry["sample_id"])
        
    with open(output, 'w') as f:
        for demo_entry in demos_data:
            key = "id" if "id" in demo_entry else "sample_id"
            if demo_entry[key] in csw_samples:
                f.write(json.dumps(demo_entry) + "\n")

    print(f"Wrote {len(csw_samples)} CSW samples to {output}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_lid", type=str, help="Path to input LID file")
    parser.add_argument("input_demos", type=str, help="Path to input demos file")
    parser.add_argument("output", type=str, help="Path to output file")
    args = parser.parse_args()
    
    main(args.input_lid, args.input_demos, args.output)