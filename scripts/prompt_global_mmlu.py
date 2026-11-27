# prompt_global_mmlu.py
"""
Script to generate responses for Global MMLU dataset using vLLM.

Usage examples:
    # Basic usage with DeepSeek model
    python prompt_global_mmlu.py \
        --language "en" \
        --output_dir "outputs/global_mmlu" \
        --model_dir "deepseek-ai/DeepSeek-R1-Distill-Llama-70B" \
        --temp 0.7 \
        --top_p 0.95 \
        --max_toks 8192 \
        --top_k 50

    # With exclusion filter
    python prompt_global_mmlu.py \
        --language "es" \
        --output_dir "outputs/global_mmlu" \
        --model_dir "Qwen/Qwen3-30B-A3B-Thinking-2507" \
        --temp 0.5 \
        --top_p 0.9 \
        --max_toks 4096 \
        --top_k 40 \
        --exclude "path/to/excluded_samples"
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

CACHE_DIR = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")  # Set your Hugging Face home directory
MODELS = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")  # Set your Hugging Face models directory

os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models/")

PROMPTS = "data/global_mmlu_lite/MMLU subject translations - all.csv"

def get_response(model_str, model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    if top_k is None:
        top_k = 50  # default value used in DeepSeek-R1 evaluation
        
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
        return get_response_gemma4(model, tokenizer, inputs, temp, top_p, max_toks, top_k) # uses same format at Qwen 3 models
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_gemma4(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    # google/gemma-4-26B-A4B-it
    # Gemma 4's chat template defaults to enable_thinking=False, which renders an already-closed,
    # empty "<|channel>thought\n<channel|>" block -- the model then answers with no CoT at all.
    # We need enable_thinking=True to get a real thinking trace, and skip_special_tokens=False so
    # the "<|channel>"/"<channel|>" markers that delimit thought vs. final answer survive
    # detokenization (see gather_gmmlu in ingest_data.py, which splits on them).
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

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params,
            chat_template_kwargs={"enable_thinking": True}))
    
def get_response_qwen3(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    # Qwen/Qwen3-30B-A3B-Thinking-2507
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

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params,))
    
def get_response_deepseek_distill(model, tokenizer, inputs, temp, top_p, max_toks, top_k):
    # max_tokens – Maximum number of tokens to generate per output sequence
    # for DeepSeek this is 32K (for CoT) + 4k (for final response after CoT) = 36K
    sampling_params = SamplingParams(temperature=temp, top_p=top_p, max_tokens=max_toks, top_k=top_k)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if len(prefill_list) > 0:
            # need to manually add special tokens
            assistant_message = {"role": "assistant", "content": '<think>\n' + prefill_list.pop(0)}
            conversation.append(assistant_message)

            cot = False # switch off to avoid adding generation prompt twice

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,            # set to True if you want token IDs instead
                        add_generation_prompt=cot,  # set based on your CoT setting
                        )
        
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params,
            ))

def save_outputs(prompts, outputs, sample_ids, output_dir):
    # https://docs.vllm.ai/en/latest/models/generative_models.html?h=llm.chat#llmchat
    for prompt, output, id, path in tqdm.tqdm(zip(prompts, outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
        # save the output to a file
        # use the sample_id as the filename
        txt = output.outputs[0].text

        # Gemma 4 is generated with skip_special_tokens=False (so the "<|channel>"/"<channel|>"
        # thought markers survive for gather_gmmlu to split on); strip the trailing turn/eos
        # markers that come along with that. No-op for the other models, which keep the default
        # skip_special_tokens=True and never emit these.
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
    """Build the vLLM engine for `model`.

    The keyword-only arguments all default to None, meaning "don't pass this to
    vLLM" -- so an unmodified call gets exactly the same engine as before these
    arguments existed. Set them to fit a large model onto smaller/fewer GPUs, e.g.
    Qwen3-Next-80B-A3B on 48GB A6000s instead of 80GB A100s: at tensor_parallel_size=4
    its bf16 weights take ~38 GiB/GPU, which leaves too little headroom under vLLM's
    default gpu_memory_utilization (0.9) and its default max_model_len (the model
    config's 262144) for the KV cache to fit -- vLLM refuses to start in that case.

    disable_custom_all_reduce=True is for tensor-parallel jobs landing on a
    cross-socket GPU pair (node-b's `SYS`-linked pairs in `nvidia-smi topo -m`,
    e.g. GPU3/GPU7), where vLLM's custom all-reduce hangs the first forward
    pass after CUDA graph capture instead of erroring.
    """
    print("Loading model: ", model)

    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    if tensor_parallel_size is not None:
        num_gpus = tensor_parallel_size

    print("Using the following GPUs: ", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    kwargs = {"model": model, "download_dir": CACHE_DIR, "tensor_parallel_size": num_gpus}

    if model == "mistralai/Mistral-Small-3.1-24B-Instruct-2503":
        # note that running this model on GPU requires over 60 GB of GPU RAM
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

    # save outputs, including prompts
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