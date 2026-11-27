# prep_lmer_data.py
"""
Prepare data for lmer (linear mixed-effects model) analysis.

Usage example:
    python prep_lmer_data.py input.jsonl output.jsonl \
        --model "gpt-3.5-turbo" \
        --condition "code-switched" \
        --language "es-en" \
        --fluency_ratings fluency-dir \
        --accuracy_ratings accuracy-dir \
        --translation_ratings translation-dir \
        --lr_ratings lr-dir \
        --word_lid word_lid-dir
"""

import analyze_outputs
import argparse
from get_csw_metrics import m_index, i_index, cmi, burstiness, memory, matrix
import json
import numpy as np
import os
import pandas as pd
import re
import sys
import tqdm
from transformers import AutoTokenizer

# Matches a trailing \boxed{N} or <score>N</score> at the end of a longer judge
# response (see the "prose ending in a score" fallback in parse_score below).
_TRAILING_SCORE_RE = re.compile(r"(?:\\boxed\{\s*([123])\s*\}|<score>\s*([123])\s*</score>)\s*$")

def parse_score(s: str):
    # formats:
    # <3>
    # <score>3</score>
    # \boxed{3}
    # <score>1
    # a longer prose explanation ending in \boxed{3} or <score>3</score>
    if (s == 1) or (s == 2) or (s == 3):
        return int(s)

    s = s.strip()

    if s in {"1", "2", "3"}:
        return int(s)
    elif s.startswith("<score>") and s.endswith("</score>"):
        s = s[len("<score>"):-len("</score>")]
    elif s == "<score>1" or s == "<score>2" or s == "<score>3":
        s = s[len("<score>"):]
    elif s.startswith("<") and s.endswith(">"):
        s = s[1:-1]
    elif s.startswith("\\boxed{") and s.endswith("}"):
        s = s[len("\\boxed{"):-1]
    else:
        # The judge sometimes writes a chain-of-thought explanation before its
        # score instead of emitting the score alone. Only accept it if the score
        # is unambiguously the last thing in the string -- never guess a score
        # out of free-form prose.
        trailing = _TRAILING_SCORE_RE.search(s)
        if trailing is not None:
            return int(trailing.group(1) or trailing.group(2))
        raise ValueError("Unknown score format: {}".format(s))
    
    if s in {"1", "2", "3"}:
        return int(s)
    else:
        raise ValueError("Unknown score format after parsing: {}".format(s))
            
def main(input, output, model, condition, language, supported, fluency_ratings, 
         accuracy_ratings, translation_ratings, lr_ratings, word_lid, mt, train_exs, mt_used, tokenize):
    fluency_data = None
    if fluency_ratings is not None:
        fluency_data = pd.read_json(fluency_ratings, lines=True)
            
    accuracy_data = None
    if accuracy_ratings is not None:
        accuracy_data = pd.read_json(accuracy_ratings, lines=True)
        
    translation_data = None
    if translation_ratings is not None:
        translation_data = analyze_outputs.gather_gmmlu(translation_ratings, language) 
        translation_data = pd.DataFrame(translation_data)
        
    lr_data = None
    if lr_ratings is not None:
        lr_data = analyze_outputs.gather_gmmlu(lr_ratings, language)
        lr_data = pd.DataFrame(lr_data)
        
    word_lid_data = None
    if word_lid is not None:
        word_lid_data = pd.read_json(word_lid, lines=True)
        
    if tokenize:
        tokenizer = AutoTokenizer.from_pretrained(model)
    
    data = []
    
    with open(input, 'r') as infile:
        for line in tqdm.tqdm(infile):
            data.append(json.loads(line))
    
    transformed_data = []
    
    for record in tqdm.tqdm(data):
        updated = {}
        
        if (("correct" not in record) and ("score" not in record)) or (("content" not in record) and ("thinking" not in record)):
            continue
        
        if "score" in record:
            record["correct"] = record["score"] if type(record["score"]) == bool else (record["score"] >= 0.5)
            
        if isinstance(record["correct"], bool):
            updated["correct"] = record["correct"] 
        elif record["correct"] == np.nan:
            updated["correct"] = False
        elif record["correct"] == None:
            updated["correct"] = False
        elif str(record["correct"]).lower() == "nan":
            updated["correct"] = False
        else:
            print("Unknown 'correct' value:", record["correct"])
            sys.exit(1)
        
        if model is not None:
            updated["model"] = model
        elif "id" in record:
            model_name = record["id"].split("__")[1]
            updated["model"] = model_name
            
        updated["condition"] = condition
        
        updated["language"] = language
        
        if "content" in record:
            updated["content"] = record["content"]
        elif "thinking" in record:
            updated["content"] = record["thinking"]
        else:
            print("No content field found in record:", record)
            sys.exit(1)
            
        updated["supported"] = supported
        updated["mt"] = mt
        updated["train_exs"] = train_exs
        updated["mt_used"] = mt_used
        updated["id"] = record["id"]
        
        if fluency_data is not None:
            match = fluency_data.loc[fluency_data["sample_id"] == record["id"]]
            
            if not match.empty:
                updated["fluency_rating"] = parse_score(match.iloc[0]["fluency_output"])
        
        if accuracy_data is not None:
            match = accuracy_data.loc[accuracy_data["sample_id"] == record["id"]]
            
            if not match.empty:
                updated["accuracy_rating"] = parse_score(match.iloc[0]["acc_output"])
        
        if translation_data is not None:
            match = translation_data.loc[translation_data["sample_id"] == record["id"]]
            
            if not match.empty:
                updated["translation_rating"] = match.iloc[0]["content"]
        
        if lr_data is not None:
            match = lr_data.loc[lr_data["sample_id"] == record["id"]]
            
            if not match.empty:
                updated["lr_rating"] = match.iloc[0]["content"]
                
        if word_lid_data is not None:
            match = word_lid_data.loc[word_lid_data["id"] == record["id"]]
            
            if not match.empty:
                lids = match.iloc[0]["word_lids"]
                
                if (len(lids) != 0):
                    updated["cmi"] = cmi(lids)
                    updated["m_index"] = m_index(lids)
                    updated["i_index"] = i_index(lids)
                    updated["burstiness"] = burstiness(lids)
                    updated["memory"] = memory(lids)
                    updated["matrix"] = matrix(lids)
                else:
                    updated["cmi"] = None
                    updated["m_index"] = None
                    updated["i_index"] = None
                    updated["burstiness"] = None
                    updated["memory"] = None
                    updated["matrix"] = None

        transformed_data.append(updated)
    
    if tokenize:
        texts = []
        for record in tqdm.tqdm(transformed_data):
            texts.append(record["content"])
            
        tokenized = tokenizer(texts, padding=True, 
                            truncation=False, return_tensors="pt")
        
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        for i, record in enumerate(tqdm.tqdm(transformed_data)):
            ids = tokenized["input_ids"][i].tolist()
            record["num_tokens"] = sum(1 for t in ids if t != pad_id and t != -100)
    
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, 'w') as outfile:
        for record in transformed_data:
            json.dump(record, outfile)
            outfile.write('\n')
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare data for lmer analysis.")
    parser.add_argument("input_file", help="Path to the input data file")
    parser.add_argument("output_file", help="Path to the output data file")
    parser.add_argument("--model", type=str, required=False, help="Model used to generate results")
    parser.add_argument("--condition", type=str, required=True, help="Experimental condition which the results come from")
    parser.add_argument("--language", type=str, required=True, help="Language of the data")
    parser.add_argument("--supported", action='store_true', help="Flag indicating if the data is from supported languages")
    parser.add_argument("--fluency_ratings", type=str, required=False, help="Path to fluency ratings")
    parser.add_argument("--accuracy_ratings", type=str, required=False, help="Path to accuracy ratings")
    parser.add_argument("--translation_ratings", type=str, required=False, help="Path to translation ratings")
    parser.add_argument("--lr_ratings", type=str, required=False, help="Path to lexical retention ratings")
    parser.add_argument("--word_lid", type=str, required=False, help="Path to word-level language ID")
    parser.add_argument("--mt", type=float, required=False, help="Machine translation performance for the language pair")
    parser.add_argument("--train_exs", type=int, required=False, help="Number of training examples")
    parser.add_argument("--mt_used", action='store_true', help="Whether MT is used to generate training data for this condition")
    parser.add_argument("--tokenize", action='store_true', help="Whether to tokenize the content and count number of tokens")
    args = parser.parse_args()
    
    main(args.input_file, args.output_file, args.model, args.condition, args.language, args.supported,
         args.fluency_ratings, args.accuracy_ratings, args.translation_ratings, args.lr_ratings, args.word_lid,
         args.mt, args.train_exs, args.mt_used, args.tokenize)