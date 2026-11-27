# sft.py
# Example usage (current implementation expects a dataset directory with splits saved via datasets.save_to_disk):
#
# 1) Train from a dataset directory containing train/val/test (each saved with datasets.save_to_disk):
# python sft.py \
#   --datapath /path/to/dataset_dir \
#   --model_name your/model-name-or-path \
#   --model_output_dir /path/to/save/model \
#   --data_output_dir /path/to/save/processed/data \
#   --batch_size 8 \
#   --r 8 \
#   --gradient_accumulation 2 \
#   --max_tokens 512 \
#   --workers 4 \
#   --bf16 \                # optional: request bf16 (will fall back to fp16 if unsupported)
#   --gc \                  # optional: enable gradient checkpointing in the script
#   --language es \         # optional: language ISO2 code used in output naming/filtering
#   --n 1000 \              # choose only one of --n or --budget
#   --memory_profile /tmp/mem_profile.json  # optional: path to dump CUDA memory snapshot
#
# 2) Train using pre-tokenized or already-processed splits saved on disk (same usage; datapath should point to folder):
# python sft.py \
#   --datapath /path/to/prepared_dataset_dir \
#   --model_name your/model-name-or-path \
#   --model_output_dir /path/to/save/model \
#   --data_output_dir /path/to/save/processed/data \
#   --batch_size 4 \
#   --r 4 \
#   --budget 100000         # token budget alternative to --n
#
# Notes:
# - datapath must be a directory containing "train", "val", and "test" splits saved with datasets.save_to_disk.
# - --data_output_dir is optional but used to save tokenized splits; saved directories are named as:
#     <language>_<model_repo_name>_tokenized/{train,val,test}
# - Only one of --n or --budget should be provided.
# - --bf16 requests bfloat16; if not supported the script will fall back to fp16.
# - --gc enables gradient checkpointing handling inside the script.
# - The script uses trust_remote_code=True when loading tokenizer/model if available (for non-standard repos).
import argparse
from datasets import load_from_disk
import evaluate
from functools import partial
import numpy as np
import os
from peft import LoraConfig, TaskType, get_peft_model
import random
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, TrainingArguments, Trainer

HF_USER = os.environ.get("HF_USER", "your-hf-username")  # Replace with your Hugging Face username
os.environ['HF_HOME'] = os.path.expandvars("${HF_HOME}/")  # Set HF cache directory

ISO2LANG = {
    "af": "Afrikaans",
    "am": "Amharic",
    "ar": "Arabic",
    "as": "Assamese",
    "az": "Azerbaijani",
    "bn": "Bengali",
    "cs": "Czech",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Farsi",
    "fr": "French",
    "ha": "Hausa",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "ig": "Igbo",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mr": "Marathi",
    "ms": "Malay",
    "ne": "Nepali",
    "pt": "Portuguese",
    "ru": "Russian",
    "sr": "Serbian",
    "su": "Sundanese",
    "sw": "Swahili",
    "te": "Telugu",
    "th": "Thai",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "wo": "Wolof",
    "yo": "Yoruba",
    "zh": "Chinese",
    "zu": "Zulu"}
TOKENIZER = None
METRIC = None

def construct_prefix(src_lang_str):
    langs = src_lang_str.split("_")
    langs = [ISO2LANG[lang] for lang in langs]

    lang_str = ", ".join(langs[:-1]) + " and " + langs[-1] if len(langs) > 1 else langs[0]

    prefix = "Translate {} to {}: ".format(lang_str, "English")

    return prefix

def preprocess_function(examples, tokenizer, max_tokens):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    prefixes = [construct_prefix(src_lang) for src_lang in examples["src_lang"]]

    inputs = [prefix + src for prefix, src in zip(prefixes, examples["src"])]

    targets = [tgt for tgt in examples["tgt"]]

    model_inputs = tokenizer(inputs, text_target=targets, max_length=max_tokens, truncation=True, padding=True)

    return model_inputs

def postprocess_text(preds, labels):

    preds = [pred.strip() for pred in preds]

    labels = [[label.strip()] for label in labels]

    return preds, labels

def compute_metrics(eval_preds, tokenizer, metric):
    preds, labels = eval_preds
    # In case the model returns more than the prediction logits
    if isinstance(preds, tuple):
        preds = preds[0]

    # Convert logits to token IDs
    if isinstance(preds, np.ndarray) and preds.ndim == 3:
        preds = np.argmax(preds, axis=-1)

    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

    # Replace -100s in the labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Some simple post-processing
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [[label.strip()] for label in decoded_labels]

    result = metric.compute(predictions=decoded_preds, references=decoded_labels)
    return {"bleu": result["score"]}

def main(datapath, model_name, model_output_dir, data_output_dir, batch_size, n, budget, language, gradient_accumulation, r, 
         max_tokens, workers, bf16=False, fp16=False, debug=False, gradient_checkpointing=False):
    print("Flash disable:", os.environ.get("FLASH_ATTENTION_FORCE_DISABLE"))
    print("RANK", os.environ.get("RANK"), "LOCAL_RANK", os.environ.get("LOCAL_RANK"))
    print("torch.cuda.device_count()", torch.cuda.device_count())

    # --- bf16 / fp16 diagnostic and safe fallback (runs in every process) ---
    print(f"PID={os.getpid()} RANK={os.environ.get('RANK')} LOCAL_RANK={os.environ.get('LOCAL_RANK')}")
    print("CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch", torch.__version__, "cuda", torch.version.cuda)
    print("torch.cuda.is_available()", torch.cuda.is_available())
    try:
        is_bf16_supported = torch.cuda.is_bf16_supported()
    except Exception:
        is_bf16_supported = False
    print("torch.cuda.is_bf16_supported()", is_bf16_supported)

    # If user requested bf16 but this process doesn't report support, fall back safely.
    fp16 = False
    if bf16:
        if not (torch.cuda.is_available() and is_bf16_supported):
            print("Warning: bf16 requested but not supported in this process. Falling back to fp16.")
            bf16 = False
            fp16 = True
        else:
            print("bf16 supported and enabled.")

    global TOKENIZER, METRIC
    
    print("Loading model and tokenizer:", model_name)
    # Some repos (distill/adapter artifacts) omit model_type in config.json.
    # First try trusting remote code (for custom model/tokenizer). Fallback to plain load.
    try:
        TOKENIZER = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)
    except Exception as e:
        print("AutoTokenizer with trust_remote_code failed:", e)
        print("Falling back to standard AutoTokenizer.from_pretrained(...)")
        TOKENIZER = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    METRIC = evaluate.load("sacrebleu")

    print("Loading dataset from:", datapath)

    data = dict()
        
    data["train"] = load_from_disk(os.path.join(datapath, "train"))
    data["val"] = load_from_disk(os.path.join(datapath, "val"))
    data["test"] = load_from_disk(os.path.join(datapath, "test"))

    print("Tokenizing dataset...")

    tokenized_data_train = data["train"].map(preprocess_function, 
                                            batched=True,
                                            fn_kwargs={"tokenizer": TOKENIZER,
                                                        "max_tokens": max_tokens}
                                           )
    tokenized_data_val = data["val"].map(preprocess_function,
                                        batched=True,
                                        fn_kwargs={"tokenizer": TOKENIZER,
                                                    "max_tokens": max_tokens}
                                       )
    tokenized_data_test = data["test"].map(preprocess_function,
                                        batched=True,
                                        fn_kwargs={"tokenizer": TOKENIZER,
                                                    "max_tokens": max_tokens}
                                       )
    
    print("Sampling to meet token budget or n...")
    if n is not None and budget is None:
        if n > 0:
            random.seed(a=42)

            tokenized_data_train = tokenized_data_train.select(random.sample(range(len(tokenized_data_train)), n))
        elif budget is not None and n is None:
            train_total = 0
            i = 0

            while train_total < budget and i < len(tokenized_data_train):
                train_total += len(tokenized_data_train[i]["input_ids"])
                i += 1

            tokenized_data_train = tokenized_data_train.select(range(i))
        else:
            print("Choose only one of n or budget.")
            sys.exit(1)

    print("Saving processed data to:", data_output_dir)

    if not os.path.exists(data_output_dir):
        os.makedirs(data_output_dir)
        os.makedirs(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name), "train"))
        os.makedirs(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name), "val"))
        os.makedirs(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name), "test"))

    tokenized_data_train.save_to_disk(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name.split("/")[1]), "train"))
    tokenized_data_val.save_to_disk(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name.split("/")[1]), "val"))
    tokenized_data_test.save_to_disk(os.path.join(data_output_dir, "{}_{}_tokenized".format(language, model_name.split("/")[1]), "test"))

    if debug:
        print("Debug mode enabled: using only 10 samples")
        tokenized_data_train = tokenized_data_train.select(range(10))
    
    compute_metrics_fn = partial(compute_metrics, tokenizer=TOKENIZER, metric=METRIC)

    print("Showing one sample from train split:")
    print("id:", tokenized_data_train[0]["id"])
    print("dataset:", tokenized_data_train[0]["dataset"])
    print("source language:", tokenized_data_train[0]["src_lang"])
    print("source text:", tokenized_data_train[0]["src"])
    print("target text:", tokenized_data_train[0]["tgt"])
    print("target language:", tokenized_data_train[0]["tgt_lang"])

    print("Tokens in one sample input:", len(tokenized_data_train[0]["input_ids"]))
    print("Tokens in one sample target:", len(tokenized_data_train[0]["labels"]))

    # Try loading model with trust_remote_code for non-standard repos.
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, 
                                                     torch_dtype=torch.bfloat16 if bf16 else torch.float16 if fp16 else "auto",
                                                     trust_remote_code=True)
    except Exception as e:
        print("AutoModelForCausalLM with trust_remote_code failed:", e)
        print("Attempting plain from_pretrained(...) (may still fail if config.json is nonstandard)")
        model = AutoModelForCausalLM.from_pretrained(model_name, 
                                                     torch_dtype=torch.bfloat16 if bf16 else torch.float16 if fp16 else "auto")

    # Handle gradient checkpointing safely under distributed training.
    # Reentrant checkpointing can break with DDP + PEFT/LoRA.
    if gradient_checkpointing:
        print("Gradient checkpointing detected. Assume distributed training.")

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False},
        )

    print(model)
    print(model.dtype)

    target_modules=[]

    if model_name == "microsoft/Phi-4-mini-reasoning":
        target_modules = ["embed_tokens", "o_proj", "qkv_proj", "gate_up_proj", "down_proj"]
    elif model_name in ["deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"]:
        target_modules = ["embed_tokens", "o_proj", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj",]
    elif model_name in ["deepseek-ai/DeepSeek-R1-Distill-Llama-8B"]:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens"]
    elif model_name in ["nvidia/Llama-3.1-Nemotron-Nano-8B-v1"]:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens"]
    elif model_name in ["google/gemma-3-4b-it"]:
        target_modules = ["embed_tokens", "k_proj", "v_proj", "q_proj", "out_proj", "fc1", "fc2",
                          "gate_proj", "up_proj", "down_proj"]
    else:
        print("Model not recognized: {}".format(model_name))
        sys.exit(1)
    
    peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, 
                             inference_mode=False, 
                             r=r, 
                             lora_alpha=32, 
                             lora_dropout=0.1,
                             target_modules=target_modules,)

    # Attach PEFT/LoRA on every rank consistently
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForLanguageModeling(tokenizer=TOKENIZER, mlm=False)

    training_args = TrainingArguments(output_dir=model_output_dir,
                                        save_strategy="epoch",
                                        eval_strategy="epoch",
                                        learning_rate=1e-3,
                                        per_device_train_batch_size=batch_size,
                                        per_device_eval_batch_size=batch_size,
                                        weight_decay=0.01,
                                        num_train_epochs=2,
                                        gradient_accumulation_steps=gradient_accumulation,
                                        bf16=bf16,
                                        fp16=fp16,
                                        dataloader_num_workers=workers,
                                        gradient_checkpointing=False, # this parameter is set manually above already
                                        ddp_find_unused_parameters=True,
                                        run_name="sft-parallel-prompts-{}-{}".format(model_name.split("/")[-1], language),)
    
    trainer = Trainer(
         model=model,
         args=training_args,
         train_dataset=tokenized_data_train,
         eval_dataset=tokenized_data_val,
         tokenizer=TOKENIZER,
         data_collator=data_collator,
         compute_metrics=compute_metrics_fn,
     )
 
    trainer.train()

    model.save_pretrained(model_output_dir)

if __name__ == "__main__":
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--datapath", type=str, required=True, help="Path to your dataset. Must be a directory containing train/val/test splits saved with datasets.save_to_disk.")
    argparse.add_argument("--model_name", type=str, required=True, help="Model name or path")
    argparse.add_argument("--model_output_dir", type=str, required=True, help="Model output directory")
    argparse.add_argument("--data_output_dir", type=str, required=False, help="Data output directory for tokenized dataset")
    argparse.add_argument("--n", type=int, help="Number of samples to use (full dataset if not specified). Choose only one of n or budget.")
    argparse.add_argument("--batch_size", type=int, help="Batch size for training and evaluation")
    argparse.add_argument("--budget", type=int, help="Token budget for training. Choose only one of n or budget.")
    argparse.add_argument("--language", type=str, help="Language to train on")
    argparse.add_argument("--debug", action="store_true", help="Enable debug mode")
    argparse.add_argument("--gradient_accumulation", type=int, default=1, help="Set gradient_accumulation_steps for training with HF Trainer")
    argparse.add_argument("--r", type=int, help="LoRA rank")
    argparse.add_argument("--max_tokens", type=int, help="Maximum number of tokens for truncation of training samples")
    argparse.add_argument("--bf16", action="store_true", help="Use bfloat16 mixed precision training")
    argparse.add_argument("--workers", type=int, help="Number of data loading workers")
    argparse.add_argument("--gc", action="store_true", help="Use gradient checkpointing")
    argparse.add_argument("--memory_profile", type=str, help="Path to save memory profile")

    torch.cuda.memory._record_memory_history()

    main(datapath=argparse.parse_args().datapath, 
         model_name=argparse.parse_args().model_name,
         model_output_dir=argparse.parse_args().model_output_dir,
         data_output_dir=argparse.parse_args().data_output_dir,
         n=argparse.parse_args().n,
         batch_size=argparse.parse_args().batch_size,
         budget=argparse.parse_args().budget,
         debug=argparse.parse_args().debug,
         language=argparse.parse_args().language,
         gradient_accumulation=argparse.parse_args().gradient_accumulation,
         r=argparse.parse_args().r,
         max_tokens=argparse.parse_args().max_tokens,
         bf16=argparse.parse_args().bf16,
         workers=argparse.parse_args().workers,
         gradient_checkpointing=argparse.parse_args().gc)

    torch.cuda.memory._dump_snapshot(argparse.parse_args().memory_profile)