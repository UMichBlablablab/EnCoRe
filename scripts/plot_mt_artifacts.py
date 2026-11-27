# plot_mt_artifacts.py
# Usage: python scripts/plot_mt_artifacts.py <infile> <outfile> --field <field_name> --language <language_code>
import argparse
from collections import Counter
from indicnlp.tokenize import indic_tokenize  
import json
import math
import matplotlib.pyplot as plt
from nlp_id.tokenizer import Tokenizer
import re

def max_char_ngram_run(text, n):
    i = 0
    max_run = 1
    run = 1
    L = len(text)

    while i + 2*n <= L:
        if text[i:i+n] == text[i+n:i+2*n]:
            run += 1
            max_run = max(max_run, run)
            i += n
        else:
            run = 1
            i += 1
    return max_run

def max_token_ngram_run(text, n=4):
    # all languages in the experiments use whitespace for word separation
    tokens = text.split()
    L = len(tokens)

    if L < 2 * n:
        return 1

    i = 0
    run = 1
    max_run = 1

    while i + 2 * n <= L:
        if tokens[i:i+n] == tokens[i+n:i+2*n]:
            run += 1
            max_run = max(max_run, run)
            i += n          # jump by one n-gram
        else:
            run = 1
            i += 1          # slide window forward

    return max_run

def normalized_entropy(ngrams):
    if not ngrams:
        return 1.0

    counts = Counter(ngrams)
    total = sum(counts.values())
    probs = [c / total for c in counts.values()]

    H = -sum(p * math.log(p) for p in probs)
    return H / math.log(len(counts))

def max_star_hash_run(text: str) -> int:
    runs = re.finditer(r"(?:[*#](?:\s+[*#])*)", text)
    return max((sum(c in "*#" for c in m.group(0)) for m in runs), default=0)

def tokenize(text: str, language: str, tokenizer: None):
    words = []
    
    if language == "id":
        words = tokenizer.tokenize(text)
    elif language == "hi":
        words = indic_tokenize.trivial_tokenize(text)
    elif language == "sw":
        words = tokenizer(text, add_special_tokens=False).tokens
    else:
        raise ValueError(f"Unsupported language for tokenization: {language}")
        
    return words

def main(infile, outfile, field, language):
    tokenizer = None
    if language == "id":
        tokenizer = Tokenizer()
        
    max_run = []
    entropy = []
    max_ngram_run = []
    max_token_quad_run = []
    with open(infile, 'r') as f:
        for line in f:
            data = json.loads(line)

            max_run.append(max_star_hash_run(data[field]))
            words = tokenize(data[field], language, tokenizer)
            max_ngram_run.append(max_char_ngram_run(data[field], 4))
            max_token_quad_run.append(max_token_ngram_run(data[field], 4))
                
            entropy.append(normalized_entropy(words))
            
    plt.boxplot(max_run, labels=["Max Run"])
    plt.ylabel("Length")
    plt.title(f"Max Run Length of '{field}' Corruptions in {language} MT Output")
    plt.savefig(outfile.replace(".png", "_max_run.png"))
        
    plt.clf()
    
    plt.boxplot(entropy, labels=["Normalized Entropy"])
    plt.ylabel("Normalized Entropy")
    plt.title(f"Normalized Entropy of '{field}' Corruptions in {language} MT Output")
    plt.savefig(outfile.replace(".png", "_entropy.png"))
    
    plt.clf()
    
    plt.boxplot(max_ngram_run, labels=["Maximum character quadrigram run"])
    plt.ylabel("Maximum character quadrigram run")
    plt.title(f"Maximum character quadrigram run of '{field}' Corruptions in {language} MT Output")
    plt.savefig(outfile.replace(".png", "_max_ngram_run.png"))
    
    plt.clf()
    
    plt.boxplot(max_token_quad_run, labels=["Maximum token quadrigram run"])
    plt.ylabel("Maximum token quadrigram run")
    plt.title(f"Maximum token quadrigram run of '{field}' Corruptions in {language} MT Output")
    plt.savefig(outfile.replace(".png", "_max_token_quad_run.png"))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot corruption results")
    parser.add_argument("infile", type=str, help="Input JSON file with corruption results")
    parser.add_argument("outfile", type=str, help="Output file for the plot")
    parser.add_argument("--field", type=str, help="Field to plot")
    parser.add_argument("--language", type=str, help="Language code for processing")
    args = parser.parse_args()
    main(args.infile, args.outfile, args.field, args.language)