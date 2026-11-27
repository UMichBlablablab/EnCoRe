# filter_translations.py

import argparse
import json
from plot_mt_artifacts import max_star_hash_run, max_char_ngram_run, max_token_ngram_run
import re
import tqdm
import unicodedata

# https://help.unbabel.com/hc/en-us/articles/360022961334-Language-Guidelines-Indonesian#4punctuation
# https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://download.microsoft.com/download/3/b/8/3b8e0ce8-4645-44a9-a8ee-a5a9e6725eb5/ibo-nga-styleguide.pdf&ved=2ahUKEwiDurTjyPeSAxW-AzQIHbYKFPgQFnoECBoQAQ&usg=AOvVaw1U25e1RB3Cd-IyXsvWiGhD
# https://en.wikipedia.org/wiki/Amharic#Punctuation
# https://taj.oasis.unc.edu/Hindi.Less.01/grammar05.html
SENT_END = r"[.!?።፧|]"

def split_sentences_multilingual(text):
    """
    Split sentences using multilingual punctuation.
    Keeps punctuation attached to sentences.
    """

    text = text.strip()

    # Split AFTER punctuation followed by whitespace
    sentences = re.split(
        rf'(?<={SENT_END})\s+',
        text
    )

    return [s for s in sentences if s]

def normalize_sentence(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.lower()
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def collapse_repeated_sentences(text):
    sentences = split_sentences_multilingual(text)

    collapsed = []
    last_norm = None

    for s in sentences:
        norm = normalize_sentence(s)

        if norm != last_norm:
            collapsed.append(s)
            last_norm = norm

    return " ".join(collapsed)

def normalize_token(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

def remove_empty_quotes(text):
    return re.sub(r'(?:(?<=\s)|^)\"\"(?:(?=\s)|$)', '', text)

def collapse_repeating_ngrams(text, max_ngram=20):
    raw_tokens = text.split()
    tokens = [normalize_token(t) for t in raw_tokens]

    output = []
    i = 0
    N = len(tokens)

    while i < N:
        collapsed = False

        for n in range(min(max_ngram, N - i), 0, -1):  # include n=1
            if i + 2*n > N:
                continue

            span = tokens[i:i+n]
            j = i + n

            while tokens[j:j+n] == span:
                j += n

            if j > i + n:
                output.extend(raw_tokens[i:i+n])  # keep original text
                i = j
                collapsed = True
                break

        if not collapsed:
            output.append(raw_tokens[i])
            i += 1

    return " ".join(output)

def main(infile, outfile, bad, field, max_repeats, quadrigram_cutoff, token_quadrigram_cutoff, collapse_repetitions):

    with open(infile, 'r', encoding='utf-8') as f, open(outfile, 'w', encoding='utf-8') as out_f, open(bad, 'w', encoding='utf-8') as bad_f:
        for line in tqdm.tqdm(f):
            data = json.loads(line)
            
            if collapse_repetitions:
                data["uncollapsed"] = data[field]
                data[field] = remove_empty_quotes(data[field])
                data[field] = collapse_repeated_sentences(data[field])
                data[field] = collapse_repeating_ngrams(data[field], max_ngram=20)
            
            max_run = max_star_hash_run(data[field])
            max_quadrigram_run = max_char_ngram_run(data[field], 4)
            max_token_quad_run = max_token_ngram_run(data[field], 4)
                   
            pass_filter = True
            if (max_repeats is not None) and (max_run > max_repeats):
                pass_filter = False
            if (quadrigram_cutoff is not None) and (max_quadrigram_run > quadrigram_cutoff):
                pass_filter = False
            if (token_quadrigram_cutoff is not None) and (max_token_quad_run > token_quadrigram_cutoff):
                pass_filter = False
            
            if pass_filter:
                out_f.write(json.dumps(data) + "\n")
            else:
                bad_f.write(json.dumps(data) + "\n")
                
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Filter translations based on entropy and repeat character thresholds",
        usage="%(prog)s <infile> <outfile> --bad <bad_file> --field <field> --entropy_cutoff <cutoff> --max_repeats <repeats> --language <lang>"
    )
    parser.add_argument("infile", type=str, help="Input JSON file with corruption results")
    parser.add_argument("outfile", type=str, help="Output file for the plot")
    parser.add_argument("--bad", type=str, help="File with bad examples")
    parser.add_argument("--field", type=str, help="Field to plot")
    parser.add_argument("--max_repeats", type=int, help="Maximum allowed repeats for filtering")
    parser.add_argument("--quadrigram_cutoff", type=int, help="Maximum allowed character quadrigram run for filtering")
    parser.add_argument("--token_quadrigram_cutoff", type=int, help="Maximum allowed token quadrigram run for filtering")
    parser.add_argument("--collapse_repetitions", action="store_true", help="Whether to post-edit text to collapse repeated sentences")
    
    args = parser.parse_args()
    main(args.infile, args.outfile, args.bad, args.field, args.max_repeats, args.quadrigram_cutoff, args.token_quadrigram_cutoff,
         args.collapse_repetitions)
