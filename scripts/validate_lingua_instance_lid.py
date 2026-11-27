# Usage: python scripts/validate_lingua_instance_lid.py

import json
from lingua import Language, LanguageDetectorBuilder
import tqdm

REFERENCE = "data/lid-validation/CSW-Reasoning-Experiments-instance-level-LID-validation.jsonl"
LANG2DETECTOR = {"Malay": Language.MALAY, "Swahili": Language.SWAHILI, "Indonesian": Language.INDONESIAN,
                 "Hindi": Language.HINDI, "Yoruba": Language.YORUBA, "English": Language.ENGLISH, }
OUTPUT = "data/lid-validation/CSW-Reasoning-Experiments-instance-level-LID-validation-with-lids-from-lingua.jsonl"

def main():
    with open(REFERENCE, 'r') as ref_f, open(OUTPUT, 'w') as out:
        reference = [json.loads(line) for line in ref_f]

        total_correct = 0
        total_samples = 0
        
        for item in tqdm.tqdm(reference):
            output_item = item.copy()
            if item["language"] not in LANG2DETECTOR:
                print("Language {} not in detector mapping. Skipping".format(item["language"]))
                continue
            
            detector = LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, LANG2DETECTOR[item["language"]]]).build()
            
            words = item["thinking"].replace("<think>", "")
            words = words.replace("</think>", "")
            words = words.split(" ")
            
            cleaned_words = []
            lids = []
            for word in words:
                if (word.strip() == "") or (not any(c.isalpha() for c in word)):
                    continue
                
                word = word.strip()
                
                cleaned_words.append(word)
                
                lid = detector.detect_language_of(word)
                lids.append(lid.iso_code_639_1.name if lid else None)
                

            output_item["word_lids"] = lids
            output_item["words"] = cleaned_words
            output_item["instance_lids"] = []
            
            for lid in list(set(lids)):
                if lid is not None:
                    output_item["instance_lids"].append(lid.lower())
            
            correct = 1 if set(output_item["instance_lids"]) == set([lid.strip() for lid in item["tgt"].split(",")]) else 0
            
            if correct == 0:
                print("Sample ID {}: Predicted LIDs: {}, Reference LIDs: {}".format(item["id"], output_item["instance_lids"], item["tgt"]))
            
            total_correct += correct
            total_samples += 1
            
            out.write(json.dumps(output_item) + "\n")

        # compute accuracy
        accuracy = total_correct / total_samples
        print("Instance-level LID accuracy: {:.4f}".format(accuracy))
    
    
if __name__=="__main__":
    main()