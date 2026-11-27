# prompt_cultural_bench.py
# Reuses some code from https://github.com/Kwai-Klear/KlearReasoner/blob/main/benchmarks/inference.py
import argparse
from datasets import load_dataset
import global_mmlu_pilot
import json
import os
import pandas as pd
import pickle
import random
import sys
import torch
import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

CACHE_DIR = ""  # Set your Hugging Face home directory
MODELS = ""  # Set your Hugging Face models directory
PROMPTS = "data/MMLU subject translations - all.csv"

CHAT_TEMPLATE = "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{ bos_token }}{{ ns.system_prompt }}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User ｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls'] %}{%- if not ns.is_first %}{{'<｜Assistant ｜><｜tool▁calls▁begin ｜><｜tool▁call▁begin ｜>' + tool['type'] + '<｜tool▁sep ｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end ｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\n' + '<｜tool▁call▁begin ｜>' + tool['type'] + '<｜tool▁sep ｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end ｜>'}}{{'<｜tool▁calls▁end ｜><｜end▁of▁sentence ｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end ｜>' + message['content'] + '<｜end▁of▁sentence ｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{{'<｜Assistant ｜>' + content + '<｜end▁of▁sentence ｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin ｜><｜tool▁output▁begin ｜>' + message['content'] + '<｜tool▁output▁end ｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\n<｜tool▁output▁begin ｜>' + message['content'] + '<｜tool▁output▁end ｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end ｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant ｜><think>\n'}}{% endif %}"
CHAT_TEMPLATE_NO_EOS = CHAT_TEMPLATE.replace('<｜end▁of▁sentence ｜>', '')

def get_response(model_str, model, tokenizer, inputs):
    if model_str == "Kwai-Klear/Klear-Reasoner-8B-SFT" or model_str == "Kwai-Klear/Klear-Reasoner-8B":
        return get_response_klear(model, tokenizer, inputs)
    elif model_str == "moonshotai/Kimi-K2-Instruct-0905":
        return get_response_kimi(model, tokenizer, inputs)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_kimi(model, tokenizer, inputs):
    """
    See https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905 for default sampling parameters.
    """
    max_tokens = 8192
    temperature = 0.6

    sampling_params = SamplingParams(max_tokens=max_tokens,
                                     temperature=temperature)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = [{"role": "system", "content": "You are Kimi, an AI assistant created by Moonshot AI."}]
        
        user_message = {"role": "user", "content": [{"type": "text", "text": input}]}
        conversation.append(user_message)
        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(
                        conversation,
                        tokenize=False,            # set to True if you want token IDs instead
                    )
        
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/moonshotai/Kimi-K2-Instruct-0905/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params))

def get_response_klear(model, tokenizer, inputs):
    """
    See https://huggingface.co/Kwai-Klear/Klear-Reasoner-8B-SFT and https://arxiv.org/pdf/2508.07629
    for default sampling parameters.

    "When we expand the inference budget to 64K and adopt the YaRN (Peng et al., 2024) method with a 
    scaling factor of 2.5, Klear-Reasoner-8B achieves optimal performance"
    """
    max_tokens = 65536
    temperature = 0.6
    top_p = 0.95
    top_k = 20
    repetition_penalty = 1.05

    sampling_params = SamplingParams(max_tokens=max_tokens,
                                     temperature=temperature,
                                     top_p=top_p,
                                     top_k=top_k,
                                     repetition_penalty=repetition_penalty,)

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
                        tokenize=False,            # set to True if you want token IDs instead
                    )
        
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params))

def save_outputs(prompts, outputs, sample_ids, output_dir):
    # https://docs.vllm.ai/en/latest/models/generative_models.html?h=llm.chat#llmchat
    for prompt, output, id, path in tqdm.tqdm(zip(prompts, outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
        # save the output to a file
        # use the sample_id as the filename
        txt = output.outputs[0].text

        if not os.path.exists(path):
            os.makedirs(path)
            
        with open(f"{path}/{id}.json", "w", encoding="utf8") as f:
            json.dump({"prompt": prompt, "content": txt}, f, ensure_ascii=False)

def load_model(model, num_gpus, mem):
    print("Loading model: ", model)
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    llm = None

    if model == "Kwai-Klear/Klear-Reasoner-8B-SFT" or model == "Kwai-Klear/Klear-Reasoner-8B":
        
        rope_scaling = {"rope_type": "yarn", "factor": 2.5, "original_max_position_embeddings": 32768}

        hf_overrides = {
            "rope_scaling": rope_scaling,
            "max_model_len":  81920
        }

        llm = LLM(model=model,
                    tensor_parallel_size=num_gpus,
                    hf_overrides=hf_overrides,
                    enforce_eager=False,
                    gpu_memory_utilization=mem,
                    download_dir=CACHE_DIR,
                    )
    elif model == "moonshotai/Kimi-K2-Instruct-0905":
        llm = LLM(model=model,
                    tensor_parallel_size=num_gpus,
                    enforce_eager=False,
                    trust_remote_code=True,
                    gpu_memory_utilization=mem,
                    download_dir=CACHE_DIR,
                    
                    )
    else:
        print("Model not supported: {}".format(model))
        sys.exit(1)
        
    return llm

def construct_prompt(example, mode):
    """
    See paper appendix for original prompt: https://aclanthology.org/2025.acl-long.1247.pdf
    """
    template = ""
    if mode == "easy":
        template = ("""To answer the following multiple-choice """
                    """question, you should choose one option """
                    """only among A,B,C,D. Instruction: You must """
                    """select one option among A,B,C,D. Do not """
                    """output any other things.\n"""
                    """ Question: {Question}\n"""
                    """ A. {Option_A}\n"""
                    """ B. {Option_B}\n"""
                    """ C. {Option_C}\n"""
                    """ D. {Option_D}""")
        
        example["prompt"] = template.format(Question=example["prompt_question"],
                                            Option_A=example["prompt_option_a"],
                                            Option_B=example["prompt_option_b"],
                                            Option_C=example["prompt_option_c"],
                                            Option_D=example["prompt_option_d"])
    else:
        template = ("""Question: {question}\n"""
                    """Answer: {answer}\n"""
                    """Is this answer true or false for this question? You must choose either True or False. Output only either 'True' or 'False' as your final answer.""")

        example["prompt"] = template.format(question=example["prompt_question"], answer=example["prompt_option"])

    return example

def main(output_dir, model_dir, num_samples, gpus, mem_util, mode, exclude):
    llm = load_model(model_dir, gpus, mem_util)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    ds = None

    if mode == "easy":
        ds = load_dataset("kellycyy/CulturalBench", "CulturalBench-Easy")
    else:
        ds = load_dataset("kellycyy/CulturalBench", "CulturalBench-Hard")

    ds = ds["test"]

    if exclude is not None and os.path.exists(exclude):
        print("Excluding samples listed in file: {}".format(exclude))
        with open(exclude, "r") as f:
            exclude_ids = f.read().splitlines()
            print("Excluding {} samples".format(len(exclude_ids)))
            ds = ds.filter(lambda example: example["data_idx"] not in exclude_ids)

    if num_samples is not None and num_samples > 0:
        # get random subset of the dataset
        random_indices = random.sample(range(len(ds)), num_samples)
        ds = ds.select(random_indices)
    else:
        print("Warning: num_samples not set or <= 0. Using all samples in the dataset.")
        num_samples = len(ds)

    ds = ds.map(construct_prompt, fn_kwargs={"mode": mode})

    input_list = []
    sample_ids = []
    file_prefixes = []

    print("Saving prompts")
    for ex in tqdm.tqdm(ds):
        if ex["prompt"] == "":
            continue

        input_list.append(ex["prompt"])
        sample_ids.append(ex["data_idx"])

        file_prefix = os.path.join(output_dir)

        if mode == "easy":
            file_prefix = os.path.join(file_prefix, "easy")

        if not os.path.exists(file_prefix):
            os.makedirs(file_prefix)

        file_prefixes.append(file_prefix)

    print("Generating responses")
    prompts, outputs = get_response(model_dir, llm, tokenizer, input_list)

    # save outputs, including prompts
    save_outputs(prompts, outputs, sample_ids, file_prefixes)

if __name__ == "__main__":
    
    if CACHE_DIR == "":
        print("CACHE_DIR not set. Attempting to read from file 'cache_dir.txt'")
        if os.path.exists("cache_dir.txt"):
            with open("cache_dir.txt", "r") as f:
                CACHE_DIR = f.read().strip()
                print("Read CACHE_DIR from file: {}".format(CACHE_DIR))
        else:
            print("File 'cache_dir.txt' not found. Please set CACHE_DIR in the script.")
            sys.exit(1)

    if MODELS == "":
        print("MODELS not set. Attempting to read from file 'models_dir.txt'")
        if os.path.exists("models_dir.txt"):
            with open("models_dir.txt", "r") as f:
                MODELS = f.read().strip()
                print("Read MODELS from file: {}".format(MODELS))
        else:
            print("File 'models_dir.txt' not found. Please set MODELS in the script.")
            sys.exit(1)

    os.environ["TRANSFORMERS_CACHE"] = CACHE_DIR
    os.environ["HF_HOME"] = CACHE_DIR
    os.environ["HF_DATASETS_CACHE"] = CACHE_DIR

    os.environ["HF_TOKEN"] = ""  # Set your Hugging Face token

    if os.environ["HF_TOKEN"] == "":
        print("HF_TOKEN is empty. Attempting to read from file 'hf_token.txt'")
        if os.path.exists("hf_token.txt"):
            with open("hf_token.txt", "r") as f:
                os.environ["HF_TOKEN"] = f.read().strip()
                print("Read HF_TOKEN from file.")
        else:
            print("HF_TOKEN not set. Please set your Hugging Face token in the script.")
            sys.exit(1)

    parser = argparse.ArgumentParser(description="Global MMLU Pilot")
    
    parser.add_argument("--output_dir", type=str, help="Output directory to save prompts and responses")
    parser.add_argument("--model_dir", type=str, help="HF directory of the model to use for generation")
    parser.add_argument("--num_samples", type=int, help="Number of samples to process.")
    parser.add_argument("--gpus", type=int, help="Number of GPUs to use.")
    parser.add_argument("--mem_util", type=float, default=0.9, help="GPU memory utilization threshold to start a new process. Default is 0.9 (90%%).")
    parser.add_argument("--easy", action="store_true", help="Use the easy version of the dataset.")
    parser.add_argument("--exclude", type=str, required=False, help="Path to file with list of sample IDs to exclude (one per line).")
    args = parser.parse_args()

    main(output_dir=args.output_dir, model_dir=args.model_dir, num_samples=args.num_samples, gpus=args.gpus,
         mem_util=args.mem_util, mode="easy" if args.easy else "hard", exclude=args.exclude)