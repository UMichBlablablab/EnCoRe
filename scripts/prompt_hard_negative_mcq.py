# prompt_hard_negative_mcq.py
# Usage: python prompt_hard_negative_mcq.py --output_dir OUTPUT_DIR --model_dir MODEL_DIR --num_samples NUM_SAMPLES --gpus NUM_GPUS --mem_util MEM_UTIL
import argparse
import ast
from datasets import load_dataset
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
QUESTIONS = "data/Culturescope_mcq_hard_questions"
PROMPTS = "data/blend_prompts.csv"
MAGISTRAL_PROMPT = "magistral_small_2506_system_prompt.txt"

def parse_lists(example):
    for col in [
        "region_choices_list",
        "source_choices_list",
        "region_choice_countries_list",
        "region_choice_region_list"
    ]:
        if isinstance(example[col], str):
            try:
                example[col] = ast.literal_eval(example[col])
            except Exception:
                example[col] = []
    return example

def get_response(model_str, model, tokenizer, inputs):
    if model_str == "Kwai-Klear/Klear-Reasoner-8B-SFT":
        return get_response_klear(model, tokenizer, inputs)
    elif model_str == "mistralai/Magistral-Small-2506":
        return get_response_magistral(model, inputs)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def load_system_prompt(filename: str) -> str:
    with open(filename, "r") as file:
        system_prompt = file.read()
    return system_prompt

def get_response_magistral(model, inputs):
    """
    See model card for recommended sampling parameters: https://huggingface.co/mistralai/Magistral-Small-2506
    """
    max_tokens = 40960
    top_p = 0.95
    temperature = 0.7

    SYSTEM_PROMPT = load_system_prompt(MAGISTRAL_PROMPT)

    sampling_params = SamplingParams(max_tokens=max_tokens,
                                     temperature=temperature,
                                     top_p=top_p,)
    
    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": input}
                        ]
        conversations.append(conversation)
        
        prompts.append(input)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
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

    if model == "Kwai-Klear/Klear-Reasoner-8B-SFT":
        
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
                    download_dir=CACHE_DIR
                    )
    elif model == "moonshotai/Kimi-K2-Instruct-0905":
        llm = LLM(model=model,
                    tensor_parallel_size=num_gpus,
                    enforce_eager=False,
                    trust_remote_code=True,
                    gpu_memory_utilization=mem,
                    download_dir=CACHE_DIR
                    )
    elif model == "mistralai/Magistral-Small-2506":
        llm = LLM(model=model,
                    tensor_parallel_size=num_gpus,
                    enforce_eager=False,
                    trust_remote_code=True,
                    gpu_memory_utilization=mem,
                    tokenizer_mode="mistral",
                    download_dir=CACHE_DIR
                    )
    else:
        print("Model not supported: {}".format(model))
        sys.exit(1)
        
    return llm

def construct_prompt(example, instructions):
    """
    See paper appendix for original prompt: https://proceedings.neurips.cc/paper_files/paper/2024/hash/8eb88844dafefa92a26aaec9f3acad93-Abstract-Datasets_and_Benchmarks_Track.html
    """
    template = ("""{question} {instruction}\n"""
                """\n"""
                """A. {Option_A}\n"""
                """B. {Option_B}\n"""
                """C. {Option_C}\n"""
                """D. {Option_D}\n"""
                """\n"""
                """Answer: """)
        
    instruction_str = instructions.loc[instructions["country"] == example["target_country"], "prompt"]
    if not instruction_str.empty:
        instruction_str = instruction_str.iloc[0].strip()
    else:
        instruction_str = ""

    example["prompt"] = template.format(question=example["source_question"].strip(),
                                        instruction=instruction_str,
                                        Option_A=example["source_choices_list"][0],
                                        Option_B=example["source_choices_list"][1],
                                        Option_C=example["source_choices_list"][2],
                                        Option_D=example["source_choices_list"][3],)
    
    return example

def main(output_dir, model_dir, num_samples, gpus, mem_util, debug, exclude):
    llm = load_model(model_dir, gpus, mem_util)

    tokenizer = None
    if model_dir != "mistralai/Magistral-Small-2506":
        tokenizer = AutoTokenizer.from_pretrained(model_dir)

    instructions = pd.read_csv(PROMPTS)

    country2language = dict(zip(instructions[instructions.columns[0]], instructions[instructions.columns[1]]))

    datasets = dict()

    for region in os.listdir(QUESTIONS):
        region_path = os.path.join(QUESTIONS, region)
        region = region_path.split("_")[-1].replace(".csv", "")

        region_ds = load_dataset("csv", data_files=region_path)

        datasets[region] = region_ds["train"]

        # Convert stringified lists to real lists
        datasets[region] = datasets[region].map(parse_lists)

        # exclude samples if exclude file is provided
        if exclude is not None and os.path.exists(exclude):
            with open(exclude, "r") as f:
                exclude_ids = f.read().splitlines()
            print(f"Excluding {len(exclude_ids)} samples from {region} dataset based on exclude file.")
            datasets[region] = datasets[region].filter(lambda x: x["ID"] not in exclude_ids)

        if num_samples is not None and num_samples > 0:
            # get random subset of the dataset
            random_indices = random.sample(range(len(datasets[region])), min(len(datasets[region]), num_samples))
            datasets[region] = datasets[region].select(random_indices)
        else:
            print("Warning: num_samples not set or <= 0. Using all samples in the dataset.")

        datasets[region] = datasets[region].map(construct_prompt, fn_kwargs={"instructions": instructions})

    input_list = []
    sample_ids = []
    file_prefixes = []

    if debug:
        print("Debug mode: using only 2 samples per region")
        for region in datasets:
            datasets[region] = datasets[region].select(range(min(2, len(datasets[region]))))

    print("Saving prompts")
    for region in datasets:
        for ex in tqdm.tqdm(datasets[region]):
            if ex["prompt"] == "":
                continue

            # get language metadata for answer choices
            ex["lang_question"] = country2language[ex["target_country"]]
            ex["lang_a"] = country2language[ex["region_choice_countries_list"][0]]
            ex["lang_b"] = country2language[ex["region_choice_countries_list"][1]]
            ex["lang_c"] = country2language[ex["region_choice_countries_list"][2]]
            ex["lang_d"] = country2language[ex["region_choice_countries_list"][3]]

            input_list.append(ex["prompt"])
            sample_ids.append(ex["ID"])

            file_prefix = os.path.join(output_dir)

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
    parser.add_argument("--num_samples", type=int, help="Number of samples to process per region.")
    parser.add_argument("--gpus", type=int, help="Number of GPUs to use.")
    parser.add_argument("--mem_util", type=float, default=0.9, help="GPU memory utilization threshold to start a new process. Default is 0.9 (90%%).")
    parser.add_argument("--debug", action="store_true", help="If set, run in debug mode with fewer samples.")
    parser.add_argument("--exclude", type=str, required=False, help="Path to file with list of sample IDs to exclude (one per line).")
    args = parser.parse_args()

    main(output_dir=args.output_dir, model_dir=args.model_dir, num_samples=args.num_samples, gpus=args.gpus,
         mem_util=args.mem_util, debug=args.debug, exclude=args.exclude)