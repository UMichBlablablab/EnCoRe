# Usage: python scripts/validate_word_lid.py
"""
<MS>"tidak pernah bertemu dengannya"</MS>
"""
import fasttext
from GlotScript import sp
from huggingface_hub import hf_hub_download
import jieba
from lingua import Language, LanguageDetectorBuilder
import pandas as pd
import re
import tqdm

DATA = "data/lid-validation/CSW Reasoning Experiments - instance-level LID validation.csv"
OUTPUT = "data/lid-validation/word-level-lid-validation.jsonl"
LANG2DETECTOR = {"MS": LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, Language.MALAY, Language.CHINESE]).build(),
                 "ID": LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, Language.INDONESIAN, Language.CHINESE]).build(),
                 "HI": LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, Language.HINDI, Language.CHINESE]).build(),
                 "SW": LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, Language.SWAHILI, Language.CHINESE]).build(),
                 "YO": LanguageDetectorBuilder.from_languages(*[Language.ENGLISH, Language.YORUBA, Language.CHINESE]).build(),}
SUPPORTED = {"Malay": "MS", "Indonesian": "ID", "Hindi": "HI", "Swahili": "SW", "Yoruba": "YO", "Amharic": "AM",
             "Igbo": "IG"}

ENG_DICT = "scripts/words"

def load_eng_dict():
    with open(ENG_DICT, "r") as f:
        eng_words = set([line.strip().lower() for line in f])
    return eng_words

def main():
    model_path = hf_hub_download(repo_id="facebook/fasttext-language-identification", filename="model.bin")
    model = fasttext.load_model(model_path)
    
    english_words = load_eng_dict()
    
    # construct reference data
    df = pd.read_csv(DATA)
    accs = []
    instance_accs = []
    with open(OUTPUT, "w") as f_out:
        for idx, row in tqdm.tqdm(df.iterrows()):
            if row["prompt language"] not in SUPPORTED:
                print("Warning: Skipping unsupported language in row {}: {}".format(idx, row["prompt language"]))
                continue
            lang = SUPPORTED[row["prompt language"]]
            
            detector = None
            if lang in LANG2DETECTOR:
                detector = LANG2DETECTOR[lang]
                
            words = []
            ref_lids = []
            detected_lids = []
            
            output_item = {
                "prompt": "",
                "input": "",
                "content": row["cot"],
                "annotation": row["word_lid"],
                "dataset": "Global MMLU",
                "src_lang": row["prompt language"],
                "tgt_lang": row["prompt language"],
                "tgt": "",
                "language": row["prompt language"],
                "id": row["sample id"],
                "answer": "",
                "reference": "",
                "option_a": "",
                "option_b": "",
                "option_c": "",
                "option_d": "",
                "correct": "",
                "spans": []
                }
            
            text = row["word_lid"]
            pattern = r'<([A-Z]{2})>(.*?)</\1>'
            matches = re.findall(pattern, text, re.DOTALL)
            
            for lang, span in matches:
                output_item["spans"].append({"lang": lang, "span": span})
                toks = span.replace("<think>", "")
                toks = toks.replace("</think>", "")
                toks = toks.split()
                
                for tok in toks:
                    
                    if (tok.strip() == "") or (not any(c.isalpha() for c in tok)):
                        continue
                    
                    word = re.sub(r'^[^\w\s]+|[^\w\s]+$', '', tok, flags=re.UNICODE).strip()
                    
                    words.append(word)
                    
                    ref_lids.append(lang)
                    
                    if detector is not None:
                        detected_lid = detector.detect_language_of(word)
                        
                        if detected_lid is None:
                            print(f"Warning: Could not detect language for word: {word}")
                            detected_lid = "OTHER"
                            detected_lids.append(detected_lid)
                        elif detected_lid.iso_code_639_1.name == "ZH": # need extra segmentation
                            zh_words = list(jieba.cut(word, cut_all=False))
                            
                            # replace last word entry with zh_words
                            words = words[:-1] + zh_words
                            
                            # expand detected_lid to match len(zh_words)
                            detected_lids.extend([detected_lid.iso_code_639_1.name] * len(zh_words))
                        else:
                            detected_lids.append(detected_lid.iso_code_639_1.name)
                    elif row["prompt language"] == "Amharic":
                        script_id = sp(word)
                    
                        if script_id[0] == "Ethi":
                            detected_lid = "AM"
                            detected_lids.append(detected_lid)
                        elif script_id[0] == "Latn":
                            detected_lid = "EN"
                            detected_lids.append(detected_lid)
                        elif script_id[0] == "Hani":
                            lid = "ZH"
                            
                            zh_words = list(jieba.cut(word, cut_all=False))
                                
                            # replace last word entry with zh_words
                            words = words[:-1] + zh_words
                            
                            detected_lids.extend([lid] * len(zh_words))
                        else:
                            print(f"Warning: Unsupported script for Amharic language detection: {script_id[0]}")
                            print(f"Word: {word}")
                            detected_lid = "OTHER"
                            detected_lids.append(detected_lid)
                    elif row["prompt language"] == "Igbo":
                        lid = model.predict(word.replace("\n", ""))[0][0].replace("__label__", "").split("_")[0]
                    
                        if lid == "ibo":
                            detected_lid = "IG"
                            detected_lids.append(detected_lid)
                        elif lid == "eng":
                            detected_lid = "EN"
                            detected_lids.append(detected_lid)
                        elif lid == "zho":
                            lid = "ZH"
                            
                            zh_words = list(jieba.cut(word, cut_all=False))
                                
                            # replace last word entry with zh_words
                            words = words[:-1] + zh_words
                            
                            detected_lids.extend([lid] * len(zh_words))
                        else:
                            # strip non-alpha characters from edges of word and check if English
                            word = word.strip(".,!?\"'()[]{}<>")
                            if word.lower() in english_words:
                                detected_lid = "EN"
                                detected_lids.append(detected_lid)
                            else:
                                print(f"Warning: Other language detected: {lid}")
                                print(f"Word: {word}")
                            
                                detected_lid = "OTHER"
                                detected_lids.append(detected_lid)
              
            accuracy = sum([1 if ref == det else 0 for ref, det in zip(ref_lids, detected_lids)]) / len(ref_lids) if ref_lids else 0
            accs.append(accuracy)
            
            instance_accuracy = 1.0 if set(ref_lids) == set(detected_lids) else 0.0
            instance_accs.append(instance_accuracy)
            output_item["words"] = words
            output_item["ref_lids"] = ref_lids
            output_item["detected_lids"] = detected_lids
            output_item["accuracy"] = accuracy
            
            
            
            f_out.write(f"{output_item}\n")
    
    avg_acc = sum(accs) / len(accs) if accs else 0
    print(f"Average word-level LID accuracy on single reasoning instance: {avg_acc:.4f}")
    
    avg_instance_acc = sum(instance_accs) / len(instance_accs) if instance_accs else 0
    print(f"Average instance-level LID accuracy (by aggregating word LIDs): {avg_instance_acc:.4f}")
    
    
    print("Accuracy of word-level LID per language:")
    lang2accs = {}
    lang2instance_accs = {}
    
    for idx, row in df.iterrows():
        if row["prompt language"] not in SUPPORTED:
            continue
        
        lang = SUPPORTED[row["prompt language"]]
        
        if lang not in lang2accs:
            lang2accs[lang] = []
            
        if lang not in lang2instance_accs:
            lang2instance_accs[lang] = []
            
        lang2accs[lang].append(accs[idx])
        lang2instance_accs[lang].append(instance_accs[idx])
    
    for lang, accs in lang2accs.items():
        print(f"  {lang}: {sum(accs) / len(accs):.4f}")
    
    print("Accuracy of instance-level LID per language (by aggregating word LIDs):")
    for lang, instance_accs in lang2instance_accs.items():
        print(f"  {lang}: {sum(instance_accs) / len(instance_accs):.4f}")
        
    
    
if __name__ == "__main__":
    main()