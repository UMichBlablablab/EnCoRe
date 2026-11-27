# curate_mt.py

import argparse
from build_language_parallel_prompts import build_chat, preprocess_function
from datasets import load_dataset
import os
from sft import construct_prefix
from transformers import AutoTokenizer
from utils import split_train_eval_test, save_dataset, apply_token_budget

os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")

def construct_prompt(example, model, src_lang):
     # convert 3-character ISO codes to 2-character equivalents
    if (src_lang == "swa") or (src_lang == "swh"):
        src_lang = "sw"
    elif (src_lang == "ibo"):
        src_lang = "ig"
    elif (src_lang == "msa") or (src_lang == "zsm"):
        src_lang = "ms"
    elif (src_lang == "yor"):
        src_lang = "yo"
    elif (src_lang == "amh"):
        src_lang = "am" 
    elif (src_lang == "npi"):
        src_lang = "ne"
    elif (src_lang == "tel"):
        src_lang = "te"
    elif (src_lang == "vie"):
        src_lang = "vi"
    elif (src_lang == "ind"):
        src_lang = "id"
    elif (src_lang == "hin"):
        src_lang = "hi"
    else:
        raise ValueError(f"Unsupported source language: {src_lang}")
    
    example["instruction"] = construct_prefix(src_lang)

    # fill empty thinking
    answer = example["target_text"]
    
    if model.startswith("deepseek-ai") or model == "microsoft/Phi-4-reasoning" or model.startswith("Qwen"):
        empty_thinking = "<think>\n\n</think>" 
    else:
        raise NotImplementedError("Please add empty thinking format for model: {}".format(model))
    
    example["input"] = example["source_text"]

    example["output"] = empty_thinking + answer

    example["history"] = []
    
    return example

def swap_nllb(src, tgt, example):
    example[src] = example["translation"][src]
    example[tgt] = example["translation"][tgt]
    return example

def add_nllb_lang_codes(example, src_lang, tgt_lang):
    example["source_lang"] = src_lang
    example["target_lang"] = tgt_lang
    return example

def extract_text(example, src, tgt):
    example[src] = example["translation"][src]
    example[tgt] = example["translation"][tgt]
    
    return example

def main(src: str, tgt: str, tokens: int, model: str, output_dir: str, n: int, max_out_tokens: int):
    ds = None
    
    if (src == "zsm") and (tgt == "eng"): # this language pair is stored in the reverse order in NLLB
        ds = load_dataset("allenai/nllb", "eng_Latn-zsm_Latn", trust_remote_code=True)["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("zsm_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("zsm_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "zsm", "eng"))
    elif (src == "swh") and (tgt == "eng"): # this language pair is stored in the reverse order in NLLB
        ds = load_dataset("allenai/nllb", "eng_Latn-swh_Latn", trust_remote_code=True)["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("swh_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("swh_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "swh", "eng"))
    elif (src == "npi") and (tgt == "eng"): # needs order swap
        ds = load_dataset("allenai/nllb", "eng_Latn-npi_Deva")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("npi_Deva", "eng_Latn", example))
        
        ds = ds.rename_column("eng_Latn", "target_text")
        ds = ds.rename_column("npi_Deva", "source_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "npi", "eng"))
    elif (src == "ibo") and (tgt == "eng"): # this language pair is stored in the reverse order in NLLB
        ds = load_dataset("allenai/nllb", "eng_Latn-ibo_Latn")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("ibo_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("ibo_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "ibo", "eng"))
    elif (src == "yor") and (tgt == "eng"): # this language pair is stored in the reverse order in NLLB
        ds = load_dataset("allenai/nllb", "eng_Latn-yor_Latn")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("yor_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("yor_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "yor", "eng"))
    elif (src == "amh") and (tgt == "eng"):
        ds = load_dataset("allenai/nllb", "amh_Ethi-eng_Latn")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(extract_text, fn_kwargs={"src": "amh_Ethi", "tgt": "eng_Latn"})
        
        ds = ds.rename_column("amh_Ethi", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "amh", "eng"))        
    elif (src == "tel") and (tgt == "eng"):
        ds = load_dataset("allenai/nllb", "eng_Latn-tel_Telu")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("tel_Telu", "eng_Latn", example))
        
        ds = ds.rename_column("tel_Telu", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "tel", "eng"))
    elif (src == "vie") and (tgt == "eng"): # needs swap
        ds = load_dataset("allenai/nllb", "eng_Latn-vie_Latn")["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("vie_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("vie_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "vie", "eng"))
    elif (src == "ind") and (tgt == "eng"): # needs swap
        # workaround for corrupted Indonesian metadata
        ds = load_dataset("allenai/nllb", "eng_Latn-ind_Latn",
                            verification_mode="no_checks",)["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("ind_Latn", "eng_Latn", example))
        
        ds = ds.rename_column("ind_Latn", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "ind", "eng"))
    elif (src == "hin") and (tgt == "eng"): # needs swap
        # workaround for corrupted Indonesian metadata
        ds = load_dataset("allenai/nllb", "eng_Latn-hin_Deva",
                            verification_mode="no_checks",)["train"]
        
        print(ds[0])
        
        ds = ds.shuffle(seed=42)

        if n == -1:
            n = len(ds)
            
        n = min(n, len(ds))
            
        ds = ds.select(range(n))
        
        ds = ds.map(lambda example: swap_nllb("hin_Deva", "eng_Latn", example))
        
        ds = ds.rename_column("hin_Deva", "source_text")
        ds = ds.rename_column("eng_Latn", "target_text")
        
        ds = ds.map(lambda example: add_nllb_lang_codes(example, "hin", "eng"))
        
    ds = ds.map(lambda example: construct_prompt(example, model, src))
    ds = ds.map(build_chat, fn_kwargs={"model": model})
        
    ds = ds.shuffle(seed=42)
    
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = ds.map(lambda x: {"formatted_in_chat": tokenizer.apply_chat_template(x["in_chat"], 
                                                                               tokenize=False, 
                                                                               add_generation_prompt=False)})
    
    data = data.map(lambda x: {"formatted_out_chat": tokenizer.apply_chat_template(x["out_chat"], 
                                                                               tokenize=False, 
                                                                               add_generation_prompt=False)})
    
    data = data.map(preprocess_function, batched=False, fn_kwargs={"tokenizer": tokenizer,
                                                                   "model": model})
    
    # enforce token budget
    train_eval_test_ids = apply_token_budget(data, max_out_tokens, tokens)

    data_dict = split_train_eval_test(data, train_eval_test_ids)
    
    save_dataset(data_dict, output_dir)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate machine translation datasets.")
    parser.add_argument('--src', type=str, required=True, help='Source language code')
    parser.add_argument('--tgt', type=str, required=True, help='Target language code')
    parser.add_argument('--tokens', type=int, required=True, help='Token budget')
    parser.add_argument('--model', type=str, required=True, help='Huggingface model name or path')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for curated dataset')
    parser.add_argument('--n', type=int, default=-1, help='Number of training samples to subsample (Tatoeba is overly large for our purposes)')
    parser.add_argument('--max_out_tokens', type=int, required=True, 
                        help='Maximum number of output tokens to consider an example valid')
    args = parser.parse_args()
    
    main(args.src, args.tgt, args.tokens, args.model, args.output_dir, args.n, args.max_out_tokens)