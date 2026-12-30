"""Script to generate responses for Global MMLU dataset using vLLM.

Usage examples:
    # Basic usage with DeepSeek model
    python prompt_global_mmlu.py         --language "en"         --output_dir "outputs/global_mmlu"         --model_dir "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"         --temp 0.7         --top_p 0.95         --max_toks 8192         --top_k 50

    # With exclusion filter
    python prompt_global_mmlu.py         --language "es"         --output_dir "outputs/global_mmlu"         --model_dir "Qwen/Qwen3-30B-A3B-Thinking-2507"         --temp 0.5         --top_p 0.9         --max_toks 4096         --top_k 40         --exclude "path/to/excluded_samples"
"""

import argparse
from build_evaluation import filter_reasoning, PREFIXES
from datasets import load_dataset, Dataset
import global_mmlu_pilot
import json
import os
import pandas as pd
import torch
import tqdm
from utils import filter_ids
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

CACHE_DIR = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")
MODELS = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")

os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")

PROMPTS = "data/global_mmlu_lite/MMLU subject translations - all.csv"

def get_response(model_str, model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    if top_k is None:
        top_k = 50
        
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-70B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "Qwen/Qwen3-30B-A3B-Thinking-2507":
        return get_response_qwen3(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "Qwen/Qwen3-Next-80B-A3B-Thinking":
        return get_response_qwen3(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    elif model_str == "google/gemma-4-26B-A4B-it":
        return get_response_gemma4(model, tokenizer, inputs, temp, top_p, max_toks, top_k)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_gemma4(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    sampling_params = SamplingParams(temperature=temp, top_p=top_p, max_tokens=max_toks, top_k=top_k,
                                      skip_special_tokens=False)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []

        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True)

        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,
            chat_template_kwargs={"enable_thinking": True}))
    
def get_response_qwen3(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    sampling_params = SamplingParams(temperature=temp, top_p=top_p, max_tokens=max_toks, top_k=top_k)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False)
        
        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,))
    
def get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    sampling_params = SamplingParams(temperature=temp, top_p=top_p, max_tokens=max_toks, top_k=top_k)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if len(prefill_list) > 0:
            assistant_message = {"role": "assistant", "content": '<think>\n' + prefill_list.pop(0)}
            conversation.append(assistant_message)

            cot = False

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,
                        add_generation_prompt=cot,
                        )
        
        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,
            ))

def save_outputs(prompts, outputs, sample_ids, output_dir):
    for prompt, output, id, path in tqdm.tqdm(zip(prompts, outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
        txt = output.outputs[0].text

        while True:
            stripped = txt.removesuffix("<eos>").removesuffix("<turn|>").rstrip("\n")
            if stripped == txt:
                break
            txt = stripped

        id = id.split("/")[-1]

        if not os.path.exists(path):
            os.makedirs(path)
            
        with open(f"{path}/{id}.json", "w", encoding="utf8") as f:
            json.dump({"prompt": prompt, "content": txt}, f, ensure_ascii=False)

def load_model(model, *, gpu_memory_utilization=None, max_model_len=None,
               enforce_eager=None, tensor_parallel_size=None,
               disable_custom_all_reduce=None):
    """Build the vLLM engine for `model`."""
    print("Loading model: ", model)

    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if tensor_parallel_size is not None:
        num_gpus = tensor_parallel_size

    print("Using the following GPUs: ", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    kwargs = {"model": model, "download_dir": CACHE_DIR, "tensor_parallel_size": num_gpus}

    if model == "mistralai/Mistral-Small-3.1-24B-Instruct-2503":
        kwargs["tokenizer_mode"] = "mistral"

    if gpu_memory_utilization is not None:
        kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if max_model_len is not None:
        kwargs["max_model_len"] = max_model_len
    if enforce_eager is not None:
        kwargs["enforce_eager"] = enforce_eager
    if disable_custom_all_reduce is not None:
        kwargs["disable_custom_all_reduce"] = disable_custom_all_reduce

    return LLM(**kwargs)

def main(language, output_dir, model_dir, temp, top_p, max_toks, top_k, exclude):
    data = load_dataset("CohereLabs/Global-MMLU", language)["test"]
    
    print("Loaded {} samples from Global MMLU in language: {}".format(len(data), language))
    
    data = filter_ids(data, exclude)
    
    data = Dataset.from_list(data)
    
    data = data.filter(filter_reasoning)
    
    print("Filtered to {} reasoning samples".format(len(data)))
    
    llm = load_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    with open(os.path.expanduser(PREFIXES), "r") as f:
        prefixes_df = pd.read_csv(f)
        print(prefixes_df.head())
        
    data = data.map(global_mmlu_pilot.construct_prompt, 
                    fn_kwargs={"language": language,
                               "prefixes_df": prefixes_df})
    input_list = []
    sample_ids = []
    file_prefixes = []

    print("Saving prompts for {} split".format(language))
    for ex in tqdm.tqdm(data):
        if ex["prompt"] == "":
            continue
        
        input_list.append(ex["prompt"])
        sample_ids.append(ex["sample_id"])

        file_prefix = os.path.join(output_dir, language, os.path.dirname(ex['sample_id']))

        if not os.path.exists(file_prefix):
            os.makedirs(file_prefix)

        file_prefixes.append(file_prefix)

    print("Generating responses for {} split".format(language))
    prompts, outputs = get_response(model_dir, llm, tokenizer, input_list, temp, top_p, max_toks, top_k)

    save_outputs(prompts, outputs, sample_ids, file_prefixes)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Global MMLU Pilot")
    parser.add_argument("--language", type=str, required=True, help="Language to process")
    parser.add_argument("--output_dir", type=str, help="Output directory to save prompts and responses")
    parser.add_argument("--model_dir", type=str, help="HF directory of the model to use for generation")
    parser.add_argument("--temp", type=float, required=True, help="Temperature for sampling")
    parser.add_argument("--top_p", type=float, required=True, help="Top-p for sampling")
    parser.add_argument("--max_toks", type=int, required=True, help="Maximum number of tokens to generate per output sequence")
    parser.add_argument("--top_k", type=int, required=True, help="Top-k for sampling")
    parser.add_argument("--exclude", nargs="+", type=str, required=False, help="Exclude certain samples")
    args = parser.parse_args()

    main(language=args.language, output_dir=args.output_dir, model_dir=args.model_dir, temp=args.temp, top_p=args.top_p, 
         max_toks=args.max_toks, top_k=args.top_k, exclude=args.exclude)
