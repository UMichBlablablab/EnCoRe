# translate_reasoning_answers.py

import os
import argparse
from datasets import Dataset as HFDataset
import json
import time
import torch
import tqdm
from transformers import SeamlessM4Tv2ForTextToText, AutoTokenizer, AutoModelForSeq2SeqLM

CACHE_DIR = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")  # Set your Hugging Face home directory
MAX_REQUESTS_PER_SECOND = 2
DELAY_BETWEEN_REQUESTS = 1 / MAX_REQUESTS_PER_SECOND

last_request_time = time.time()

def main(input_jsonl, src_language, tgt_language, output_jsonl, translator, debug, translate_target,
         batch_size):
    print("Loading dataset from:", input_jsonl)

    # Robustly read newline-delimited JSON (JSONL), skip invalid lines, and normalize fields
    records = []
    with open(input_jsonl, "r", encoding="utf8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: skipping invalid JSON on line {i}")
                continue

            # drop "reference" fields
            if "reference" in obj:
                del obj["reference"]

            # verify reasoning
            if (isinstance(obj.get("score"), bool)) or (isinstance(obj.get("score"), float) and (obj.get("score") in [0.0, 1.0])):
                if obj["score"]:
                    
                    # split by newlines to create reasonable sized chunks for translation
                    sentences = obj[translate_target].split("\n") 
                    
                    formatting = []
                    formatting_idxs = []
                    
                    for i, s in enumerate(sentences):
                        if (s.strip() == "") or (not any(c.isalpha() for c in s)):
                            formatting.append(s)
                            formatting_idxs.append(i)
                    
                    obj["sentences"] = sentences
                    obj["formatting"] = formatting 
                    obj["formatting_idxs"] = formatting_idxs
                    
                    records.append(obj)
                else:
                    continue
            else:
                print(f"Record on line {i} does not have a valid 'score' field indicating correctness and will not be added to the dataset.")
                print(type(obj.get("score")), obj.get("score"))
    if len(records) == 0:
        raise ValueError("No valid records loaded from input JSONL.")

    # Convert to HF Dataset for downstream processing
    data = HFDataset.from_list(records)
    
    if debug:
        print("Debug mode enabled: using only first record")
        data = data.select(range(min(1, len(data))))  # Use .select() instead of slicing
        
        print("Sample data entry:", data[0])

    print("Translating", translate_target, "from", src_language, "to", tgt_language)
    
    model, tokenizer = None, None
    
    if translator == "facebook/seamless-m4t-v2-large":
        model = SeamlessM4Tv2ForTextToText.from_pretrained("facebook/seamless-m4t-v2-large", 
                                                           cache_dir=CACHE_DIR)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model.to(device)
        
        model.eval()
        
        tokenizer = AutoTokenizer.from_pretrained("facebook/seamless-m4t-v2-large", cache_dir=CACHE_DIR)
        # process in batches to avoid OOM
        
        with open(output_jsonl, "w", encoding="utf8") as out_f:
            for i in tqdm.tqdm(range(len(data)), desc="Translating"):
                sentences = data[i]["sentences"]
                
                #select non-empty sentences
                sentences = [sent for idx, sent in enumerate(sentences) if idx not in data[i]["formatting_idxs"]]
                
                translated_sentences = []
                
                for batch_start in tqdm.tqdm(range(0, len(sentences), batch_size)):
                    batch_end = min(batch_start + batch_size, len(sentences))
                    batch_texts = sentences[batch_start:batch_end]
                
                    inputs = tokenizer(batch_texts,
                                    return_tensors="pt",
                                    padding=True,
                                    truncation=False).to(device)
                
                    with torch.no_grad():
                        outputs = model.generate(**inputs, 
                                                tgt_lang=tgt_language)
                
                    batch_translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    translated_sentences.extend(batch_translations)
                
                    # free intermediate tensors
                    del inputs, outputs
                    
                # add back empty lines
                for idx, s in zip(data[i]["formatting_idxs"], data[i]["formatting"]):
                    translated_sentences.insert(idx, s)
                    
                full_translation = "\n".join(translated_sentences)
                
                # Write immediately instead of buffering
                entry = data[i]
                entry["translation"] = full_translation
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    elif translator == "facebook/nllb-200-3.3B":
        model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-3.3B", cache_dir=CACHE_DIR)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model.to(device)
        
        model.eval()
        
        tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-3.3B", cache_dir=CACHE_DIR)
        # process in batches to avoid OOM
        batch_size = 4  # adjust down if still OOM, up if GPU has capacity

        with open(output_jsonl, "w", encoding="utf8") as out_f:
            for i in tqdm.tqdm(range(len(data)), desc="Translating"):
                sentences = data[i]["sentences"]
                
                #select non-empty sentences
                sentences = [sent for idx, sent in enumerate(sentences) if idx not in data[i]["formatting_idxs"]]
                
                translated_sentences = []
                
                for batch_start in tqdm.tqdm(range(0, len(sentences), batch_size)):
                    batch_end = min(batch_start + batch_size, len(sentences))
                    batch_texts = sentences[batch_start:batch_end]
                
                    inputs = tokenizer(batch_texts,
                                    return_tensors="pt",
                                    padding=True,
                                    truncation=False).to(device)
                
                    with torch.no_grad():
                        outputs = model.generate(**inputs, 
                                                forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_language))
                
                    batch_translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    translated_sentences.extend(batch_translations)
                
                    # free intermediate tensors
                    del inputs, outputs
                    
                # add back empty lines
                for idx, s in zip(data[i]["formatting_idxs"], data[i]["formatting"]):
                    translated_sentences.insert(idx, s)
                    
                full_translation = "\n".join(translated_sentences)
            
                # Write immediately instead of buffering
                entry = data[i]
                entry["translation"] = full_translation
                out_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    else:
        raise NotImplementedError(f"Unsupported translator: {translator}")
  
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Translate reasoning or answer field")
    parser.add_argument("--input_jsonl", type=str, required=True, help="Path to input JSONL file with reasoning or answers")
    parser.add_argument("--src_language", type=str, required=True, help="Source language")
    parser.add_argument("--tgt_language", type=str, required=True, help="Target language")
    parser.add_argument("--output_jsonl", type=str, required=True, help="Path to output JSONL file with translated reasoning or answers")
    parser.add_argument("--translator", type=str, required=True, help="Translation service to use (e.g., google)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode with verbose logging")
    parser.add_argument("--translate_target", type=str, required=True, help="Target field to translate (e.g., 'answer')")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for translation (adjust based on GPU memory)")
    args = parser.parse_args()
    
    main(input_jsonl=args.input_jsonl,
         src_language=args.src_language,
         tgt_language=args.tgt_language,
         output_jsonl=args.output_jsonl,
         translator=args.translator,
         debug=args.debug,
         translate_target=args.translate_target,
         batch_size=args.batch_size)

# Usage Example:
# python translate_reasoning_answers.py \
#     --input_jsonl data/reasoning_answers.jsonl \
#     --src_language eng \
#     --tgt_language spa \
#     --output_jsonl data/reasoning_answers_translated.jsonl \
#     --translator facebook/seamless-m4t-v2-large \
#     --translate_target answer
#
# Or with NLLB-200 model:
# python translate_reasoning_answers.py \
#     --input_jsonl data/reasoning_answers.jsonl \
#     --src_language eng_Latn \
#     --tgt_language spa_Latn \
#     --output_jsonl data/reasoning_answers_translated.jsonl \
#     --translator facebook/nllb-200-3.3B \
#     --translate_target answer \
#     --debug