# Usage: python verify_answer_language.py --input <input> --output <output> --threshold
# <threshold> --debug
import os
import argparse
from huggingface_hub import hf_hub_download
import json
import fasttext
import tqdm

CACHE_DIR = os.path.expandvars("${HF_HOME}")
DEBUG = False

def verify_answer_language(example, lid_model, threshold, language):
    global DEBUG
    
    lines = example["answer"].split("\n")
    lines = [line for line in lines if line.strip() != ""]
    
    languages = set()
    
    for line in tqdm.tqdm(lines):
        line = line.strip()
        
        if len(line.split()) <= 4:
            continue
        
        labels, probabilities = lid_model.predict(line)
        
        for label, prob in zip(labels, probabilities):
            if prob > threshold:
                lang = label.replace("__label__", "")
                
                languages.add(lang)
    
    if DEBUG: 
        print(example["answer"])
        print(languages)
                
    return len(languages) == 1 and language in languages

def main(input: str, output: str, threshold: float, language: str):
    """{ "prompt": "<|im_start|>user Yafuatayo ni maswali ya chaguo nyingi (pamoja na majibu)
    kuhusu fizikia ya dhana."""
    count = 0
    
    with open(input, 'r', encoding='utf-8') as infile, open(output, 'w', encoding='utf-8') as outfile:
        data = [json.loads(line) for line in infile]
        
        print("Loaded {} examples.".format(len(data)))
            
        lid_model_path = hf_hub_download(repo_id="facebook/fasttext-language-identification", filename="model.bin",
                                    cache_dir=CACHE_DIR)
        lid_model = fasttext.load_model(lid_model_path)
        
        for example in tqdm.tqdm(data):
            
            valid = verify_answer_language(example, lid_model, threshold, language)
            
            if valid:
                outfile.write(json.dumps(example) + "\n")
                
                count += 1

    print("Verified {} examples.".format(count))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Verify the language of model answers in a dataset.')
    parser.add_argument('--input', type=str, required=True, help='Path to the input dataset.')
    parser.add_argument('--output', type=str, required=True, help='Path to save the verification results.')
    parser.add_argument('--threshold', type=float, required=True, help='Probability threshold for language detection.')
    parser.add_argument('--language', type=str, required=True, help='Language code to verify against.')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode.')
    args = parser.parse_args()
    
    DEBUG = args.debug
    
    main(input=args.input, output=args.output, threshold=args.threshold, language=args.language)
