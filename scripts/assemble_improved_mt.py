# Usage: python scripts/assemble_improved_mt.py <input> <output>

# input format 1:
"""
{
    "sample_id": "conceptual_physics/test/72",
    "sentence_idx": 0,
    "original_sentence": "...",
    "mt_sentence": "...",
    "improved_mt_prompt": "...",    
    "improved_mt_output": "..."
}
"""
# input format 2
# {"sample_id": "moral_scenarios/test/658", "sentence_idx": 23, "formatting": ""}

# output format
"""
{
    "sample_id": "conceptual_physics/test/72",
    "original_txt": "...",
    "mt_txt": "...",
    "improved_mt_txt": "..."
}
"""
import argparse 
import json
import re

def main(input, output):
    
    with open(input, 'r') as f:
        data = [json.loads(line) for line in f]
        
    # gather entries with matching sample_id, assemble in order of sentence_idx
    sample_dict = {}
    for entry in data:
        sample_id = entry["sample_id"]
        if sample_id not in sample_dict:
            sample_dict[sample_id] = []
        sample_dict[sample_id].append(entry)

    total_entries = 0
    rejected_improvements = 0
    with open(output, 'w') as out_f:
        for sample_id, entries in sample_dict.items():
            # sort by sentence_idx
            entries.sort(key=lambda x: x["sentence_idx"])
            
            # rename "formatting" -> "original_txt"
            entries = [
                {
                    "original_sentence": entry.get("formatting", entry.get("original_sentence", "")),
                    "mt_sentence": entry.get("mt_sentence", entry.get("formatting", "")),
                    "improved_mt_output": entry.get("improved_mt_output", entry.get("formatting", ""))
                }
                for entry in entries
            ]
            
            # some light cleaning
            # don't allow improved_mt_output to be more than 2x longer than mt_sentence, if it is, keep mt_sentence
            for entry in entries:
                # English
                if "translation (without explanation):" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("translation (without explanation):")[1].strip()
                    print("Cleaned prefix:", entry["improved_mt_output"])
                if "(Note:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(Note:")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"])
                if "Note:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Note:")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"])
                if "(As requested" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(As requested")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"]) 
                if "(This" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(This")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"]) 
                if "This translation" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("This translation")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"])
                if "Please note" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Please note")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"]) 
                if "Better translation:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Better translation:")[1].strip()
                    print("Cleaned prefix:", entry["improved_mt_output"]) 
                if "However" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("However")[0].strip()
                    print("Cleaned suffix:", entry["improved_mt_output"]) 
                    
                # Swahili
                if entry["improved_mt_output"].startswith("Hapa ni tafsiri bora zaidi kwa Kiswahili:"):
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].replace("Hapa ni tafsiri bora zaidi kwa Kiswahili:", "").strip()
                    print("Cleaned Swahili MT prefix:", entry["improved_mt_output"])
                if "Tafsiri bora:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Tafsiri bora:")[1].strip()
                    print("Cleaned suffix:", entry["improved_mt_output"]) 
                if "Tafsiri bora zaidi kwa Kiswahili:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Tafsiri bora zaidi kwa Kiswahili:")[1].strip()
                    print("Cleaned suffix:", entry["improved_mt_output"]) 
                    
                # Amharic
                if entry["improved_mt_output"].startswith("ለዚህ አስተያየት በተሻለ አማርኛ ትርጉም እነሆ፡"):
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].replace("ለዚህ አስተያየት በተሻለ አማርኛ ትርጉም እነሆ፡", "").strip()
                    print("Cleaned Amharic MT prefix:", entry["improved_mt_output"])
                if "በአማርኛ የተሻለ ትርጉም፡" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("በአማርኛ የተሻለ ትርጉም፡")[1].strip()
                    print("Cleaned Amharic MT prefix:", entry["improved_mt_output"])
                if "የተሻሻለ አማርኛ ትርጉም፡" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("የተሻሻለ አማርኛ ትርጉም፡")[1].strip()
                    print("Cleaned Amharic MT prefix:", entry["improved_mt_output"])
                if "የተሻሻለ አማርኛ ትርጉም:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("የተሻሻለ አማርኛ ትርጉም:")[1].strip()
                    print("Cleaned Amharic MT prefix:", entry["improved_mt_output"])
                
                # Hindi
                if "बेहतर हिंदी अनुवाद:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("बेहतर हिंदी अनुवाद:")[1].strip()
                    print("Cleaned Hindi prefix:", entry["improved_mt_output"])
                if "स्रोत:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("स्रोत:")[1].strip()
                    print("Cleaned Hindi prefix:", entry["improved_mt_output"])
                    
                # indonesian
                if "(Perhatikan:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(Perhatikan:")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"])
                if "Terjemahan lebih baik:"  in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Terjemahan lebih baik:")[1].strip()
                    print("Cleaned Indonesian prefix:", entry["improved_mt_output"])
                
                # ms
                if "Terjemahan yang lebih baik:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Terjemahan yang lebih baik:")[1].strip()
                    print("Cleaned prefix:", entry["improved_mt_output"])
                if "(Nota" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(Nota")[0].strip()
                    print("Cleaned trailing note:", entry["improved_mt_output"])
                    
                # Yoruba
                if "Yoruba translation:" in entry["improved_mt_output"]:
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("Yoruba translation:")[1].strip()
                    print("Cleaned Yoruba prefix:", entry["improved_mt_output"])
                    
                # Agnostic
                if ("(" in entry["improved_mt_output"]) and entry["improved_mt_output"].endswith(")") and ("(" not in entry["mt_sentence"]) and ("(" not in entry["original_sentence"]):
                    print("Original:", entry["improved_mt_output"])
                    entry["improved_mt_output"] = entry["improved_mt_output"].split("(")[0].strip()
                    print("Cleaned suffix:", entry["improved_mt_output"]) 
                if (":" in entry["improved_mt_output"]) and (":" not in entry["mt_sentence"]) and (":" not in entry["original_sentence"]):
                    candidate = entry["improved_mt_output"].split(":")[1].strip()
                    
                    if len(candidate.split(" ")) >= len(entry["improved_mt_output"].split(" "))/2:
                        print("Original:", entry["improved_mt_output"])
                        entry["improved_mt_output"] = candidate
                        print("Cleaned prefix:", entry["improved_mt_output"]) 
                
                matches = re.findall(r'"([^"]*)"', entry["improved_mt_output"])
                
                orig_matches = re.findall(r'"([^"]*)"', entry["original_sentence"])
                
                if matches and (orig_matches is None):
                    entry["improved_mt_output"] = matches[-1].replace("\"", "")
            
                if (len(entry["improved_mt_output"].split()) > (2 * len(entry["mt_sentence"].split()))) \
                    or (("translation" in entry["improved_mt_output"].lower()) and ("translation" not in entry["mt_sentence"].lower())) \
                        or (("note" in entry["improved_mt_output"].lower()) and ("note" not in entry["mt_sentence"].lower())) \
                        or (("sorry" in entry["improved_mt_output"].lower()) and ("sorry" not in entry["mt_sentence"].lower())):
                    print("Rejected:", entry["improved_mt_output"])
                    print("Original:", entry["mt_sentence"])
                    entry["improved_mt_output"] = entry["mt_sentence"]
                    rejected_improvements += 1
                total_entries += 1
            
            assembled_entry = {
                "sample_id": sample_id,
                "original_txt": "\n".join([entry["original_sentence"] for entry in entries]),
                "mt_txt": "\n".join([entry["mt_sentence"] for entry in entries]),
                "improved_mt_txt": "\n".join([entry["improved_mt_output"].replace("\n", " ") for entry in entries])
            }
            out_f.write(json.dumps(assembled_entry) + "\n")

    print(f"Total entries processed: {total_entries}")
    print(f"Rejected improvements: {rejected_improvements}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=str, help="Path to the input JSONL file containing the improved MT outputs.")
    parser.add_argument("output", type=str, help="Path to the output JSONL file where the assembled results will be saved.")
    args = parser.parse_args()

    main(args.input, args.output)