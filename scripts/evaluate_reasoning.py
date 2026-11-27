# evaluate_reasoning.py

# Usage example:
# python evaluate_reasoning.py \
    # --model_path meta-llama/Llama-2-7b \
        # --data_path /path/to/data \
            # --temperature 0.7 \
                # --top_p 0.9 \
                    # --max_length 2048 \
                        # --max_new_tokens 512 \
                            # --output_dir /path/to/output \
                                # --vllm
# 
# With LoRA weights:
# python evaluate_reasoning.py \
    # --model_path meta-llama/Llama-2-7b \
        # --lora_path /path/to/lora \
            # --data_path /path/to/data \
                # --temperature 0.7 \
                    # --top_p 0.9 \
                        # --max_length 2048 \
                            # --max_new_tokens 512 \
                                # --output_dir /path/to/output \
                                    # --vllm
#
# Using transformers backend with batch size:
# python evaluate_reasoning.py \
    # --model_path meta-llama/Llama-4-Scout-17B-16E-Instruct \
        # --data_path /path/to/data \
            # --temperature 0.7 \
                # --top_p 0.9 \
                    # --max_length 2048 \
                        # --max_new_tokens 512 \
                            # --output_dir /path/to/output \
                                # --batch_size 8

# reasoning data should have these features: ['id', 'dataset', 'src_lang', 'tgt_lang', 'src', 'tgt']

import argparse
from datasets import load_from_disk, load_dataset
import evaluate_bbeh
import json
import os
from peft import PeftModel
import torch
import tqdm
from transformers import AutoTokenizer, Llama4ForCausalLM, AutoModelForCausalLM
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from tokenizer_utils import load_tokenizer, vllm_tokenizer_kwargs, assert_llm_tokenizer_lossless
from global_piqa_prompts import (build_global_piqa_nonparallel_prompt as _build_global_piqa_prompt,
                                 validate_instruction_language)

CACHE_DIR = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")  # Set your Hugging Face home directory
os.environ["HF_HOME"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
os.environ["VLLM_CACHE_ROOT"] = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")
# HF_TOKEN must be set in the environment for gated models (see env.example.sh).
os.environ["TRANSFORMERS_VERBOSITY"] = "info"

def save_outputs(prompts, inputs, outputs, sample_ids, output_dir, dataset, src_lang, tgt_lang, tgt,
                 instruction_language=None):
    # https://docs.vllm.ai/en/latest/models/generative_models.html?h=llm.chat#llmchat
    # "input" includes special chat formatting
    # "prompt" is the raw text prompt without chat formatting
    for prompt, input, output, id, path, ds, sl, tgl, ttggtt in tqdm.tqdm(zip(prompts, inputs, outputs, sample_ids, output_dir, dataset, src_lang, tgt_lang, tgt), total=len(sample_ids), desc="Saving outputs"):
        # save the output to a file
        # use the sample_id as the filename
        txt = ""
        if not isinstance(output, str):
            txt = output.outputs[0].text
        else:
            txt = output

        if "/test/" in id:
            path = os.path.join(path, id.split("/test/")[0], "test")
            
        if not os.path.exists(path):
            os.makedirs(path)
        
        if "/test/" in id:
            id = id.split("/")[-1]  # use only the last part of the id as filename
            
        record = {"prompt": prompt, "input": input, "content": txt,
                  "dataset": ds, "src_lang": sl, "tgt_lang": tgl, "tgt": ttggtt}
        if instruction_language is not None:
            # only written for the translated-instructions variant, so re-running an
            # existing launcher still produces byte-identical files
            record["instruction_language"] = instruction_language

        with open(f"{path}/{id}.json", "w", encoding="utf8") as f:
            json.dump(record, f, ensure_ascii=False)

def get_response_lora(model_str, model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, 
                      max_new_tokens):
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, 
                                                  max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "Qwen/Qwen3-4B-Thinking-2507":
        # formatted like DeepSeek models
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "Qwen/Qwen3-8B":
        # formatted like DeepSeek models
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "microsoft/Phi-4-reasoning":
        # formatted like DeepSeek models
        return get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, max_new_tokens)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_lora_deepseek_distill(model, tokenizer, inputs, lora_path, temperature, top_p, top_k, min_p, 
                                       max_new_tokens):
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, top_p=top_p, top_k=top_k, 
                                     min_p=min_p)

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
                            add_generation_prompt=True,)
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params,
            lora_request=LoRARequest(lora_name="adapter",
                                     lora_int_id=1,
                                     lora_path=lora_path)
    ))

def evaluate_vllm_gmmlu(lora_path, model, data, output_dir, temperature, top_p, top_k, min_p, max_new_tokens):

    llm = None

    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    if lora_path is None:
        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                  **vllm_tokenizer_kwargs(model))
    else:
        print("Applying LoRA weights from {}".format(lora_path))

        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                  enable_lora=True, **vllm_tokenizer_kwargs(model))

    print("DEBUG: loaded llm type=", type(llm), "module=", getattr(llm,'__class__',None).__module__)
    assert_llm_tokenizer_lossless(llm)

    tokenizer = load_tokenizer(model)

    print("Loading reasoning data")
    data = load_from_disk(data)

    input_list = []
    sample_ids = []
    file_prefixes = []
    dataset = []
    src_lang = []
    tgt_lang = []
    tgt = []

    print("Saving prompts")
    for i in tqdm.tqdm(range(len(data))):
        input_list.append(data[i]["src"])
        sample_ids.append(data[i]["id"])
        dataset.append(data[i]["dataset"])
        src_lang.append(data[i]["src_lang"])
        tgt_lang.append(data[i]["tgt_lang"])
        tgt.append(data[i]["tgt"])

        file_prefix = output_dir

        file_prefixes.append(file_prefix)

    print("Generating responses")
    
    if lora_path is None:
        inputs, outputs = evaluate_bbeh.get_response(model, llm, tokenizer, input_list, temperature=temperature, 
                                                     top_p=top_p, top_k=top_k, min_p=min_p,
                                                     max_new_tokens=max_new_tokens)
    else:
        inputs, outputs = get_response_lora(model, llm, tokenizer, input_list, lora_path, temperature=temperature, 
                                            top_p=top_p, top_k=top_k, min_p=min_p, max_new_tokens=max_new_tokens)

    # save outputs, including prompts
    save_outputs(input_list, inputs, outputs, sample_ids, file_prefixes, dataset, src_lang, tgt_lang, tgt)
    
def build_global_piqa_nonparallel_prompt(prompt, solution0, solution1, answer_letter, instruction_language=None):
    # template lives in global_piqa_prompts.py; instruction_language=None is the original English
    return _build_global_piqa_prompt(prompt, solution0, solution1, answer_letter,
                                     instruction_language=instruction_language)

def build_macaron_prompt(q, o1, o2, o3, o4):
    template = """Question: {question}\n \
                    \n \
                    A) {option1}\n \
                    B) {option2}\n \
                    C) {option3}\n \
                    D) {option4}\n \
                    \n \
                    First, you may think step by step to solve the question.\n \
                    \n \
                    At the very end, output a single line containing only a JSON object of the form:\n \
                    {{"answer": "X"}}\n \
                    \n \
                    Replace X with the correct letter (A, B, C, or D).\n \
                    Do not include anything else on that final line.
                    """
    template = "\n".join(t.strip() for t in template.split("\n"))
    
    return template.format(question=q, option1=o1, option2=o2, option3=o3, option4=o4)

def evaluate_vllm_global_piqa_nonparallel(lora_path, model, language, output_dir, temperature, top_p, top_k, min_p, max_new_tokens,
                                          instruction_language=None):
    
    llm = None
    
    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    
    if lora_path is None:
        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                    enforce_eager=True, **vllm_tokenizer_kwargs(model))
    else:
        print("Applying LoRA weights from {}".format(lora_path))

        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                  enable_lora=True,
                    enforce_eager=True, **vllm_tokenizer_kwargs(model))

    print("DEBUG: loaded llm type=", type(llm), "module=", getattr(llm,'__class__',None).__module__)
    assert_llm_tokenizer_lossless(llm)

    tokenizer = load_tokenizer(model)

    print("Loading reasoning data")

    data = load_dataset("mrlbenchmarks/global-piqa-nonparallel", name=language)["test"]

    input_list = []
    sample_ids = []
    file_prefixes = []
    dataset = []
    src_lang = []
    tgt_lang = []
    tgt = []

    print("Saving prompts")
    for i in tqdm.tqdm(range(len(data))):
        # make two entries, one for "local" and one for English
        # match correct option back to letter of choice
        label = data[i]["label"]
            
        # local
        prompt = build_global_piqa_nonparallel_prompt(prompt=data[i]["prompt"],
                                                      solution0=data[i]["solution0"],
                                                      solution1=data[i]["solution1"],
                                                      answer_letter=label,
                                                      instruction_language=instruction_language)
        input_list.append(prompt)
        sample_ids.append(data[i]["example_id"])
        dataset.append("Global PIQA Nonparallel")
        src_lang.append(language)
        tgt_lang.append(language)
        tgt.append(label)

        file_prefix = output_dir

        file_prefixes.append(file_prefix)
        
    print("Generating responses")
    
    if lora_path is None:
        inputs, outputs = evaluate_bbeh.get_response(model, llm, tokenizer, input_list, temperature=temperature, 
                                                     top_p=top_p, top_k=top_k, min_p=min_p,
                                                     max_new_tokens=max_new_tokens)
    else:
        inputs, outputs = get_response_lora(model, llm, tokenizer, input_list, lora_path, temperature=temperature, 
                                            top_p=top_p, top_k=top_k, min_p=min_p, max_new_tokens=max_new_tokens)

    # save outputs, including prompts
    save_outputs(input_list, inputs, outputs, sample_ids, file_prefixes, dataset, src_lang, tgt_lang, tgt,
                 instruction_language=instruction_language)
    
def evaluate_vllm_macaron(lora_path, model, language, output_dir, temperature, top_p, top_k, min_p, max_new_tokens):
    
    llm = None
    
    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    
    if lora_path is None:
        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                    enforce_eager=True, **vllm_tokenizer_kwargs(model))
    else:
        print("Applying LoRA weights from {}".format(lora_path))

        llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
                  enable_lora=True,
                    enforce_eager=True, **vllm_tokenizer_kwargs(model))

    print("DEBUG: loaded llm type=", type(llm), "module=", getattr(llm,'__class__',None).__module__)
    assert_llm_tokenizer_lossless(llm)

    tokenizer = load_tokenizer(model)

    print("Loading reasoning data")
    data = load_dataset("AlaaAhmed2444/Macaron", name="MCQ")["train"]
    data = data.filter(lambda ex: ex["language"] == language)

    input_list = []
    sample_ids = []
    file_prefixes = []
    dataset = []
    src_lang = []
    tgt_lang = []
    tgt = []

    print("Saving prompts")
    for i in tqdm.tqdm(range(len(data))):
        # make two entries, one for "local" and one for English
        # match correct option back to letter of choice
        correct_letter = "" 
        if data[i]["correct_option"] == data[i]["option1"]:
            correct_letter = "A"
        elif data[i]["correct_option"] == data[i]["option2"]:
            correct_letter = "B"
        elif data[i]["correct_option"] == data[i]["option3"]:
            correct_letter = "C"
        else:
            correct_letter = "D"
            
        # english
        prompt = build_macaron_prompt(data[i]["english_question"], 
                                      data[i]["english_option1"], data[i]["english_option2"], data[i]["english_option3"], 
                                      data[i]["english_option4"])
        input_list.append(prompt)
        sample_ids.append("english_" + str(data[i]["id"]))
        dataset.append("Macaron")
        src_lang.append("English")
        tgt_lang.append("English")
        tgt.append(correct_letter)

        file_prefix = output_dir

        file_prefixes.append(file_prefix)
        
        # local
        prompt = build_macaron_prompt(data[i]["question"], 
                                      data[i]["option1"], data[i]["option2"], data[i]["option3"], data[i]["option4"])
        input_list.append(prompt)
        sample_ids.append(data[i]["id"])
        dataset.append("Macaron")
        src_lang.append(language)
        tgt_lang.append(language)
        tgt.append(correct_letter)

        file_prefix = output_dir

        file_prefixes.append(file_prefix)

    print("Generating responses")
    
    if lora_path is None:
        inputs, outputs = evaluate_bbeh.get_response(model, llm, tokenizer, input_list, temperature=temperature, 
                                                     top_p=top_p, top_k=top_k, min_p=min_p,
                                                     max_new_tokens=max_new_tokens)
    else:
        inputs, outputs = get_response_lora(model, llm, tokenizer, input_list, lora_path, temperature=temperature, 
                                            top_p=top_p, top_k=top_k, min_p=min_p, max_new_tokens=max_new_tokens)

    # save outputs, including prompts
    save_outputs(input_list, inputs, outputs, sample_ids, file_prefixes, dataset, src_lang, tgt_lang, tgt)
    
def evaluate_transformers(lora_path, model, data, output_dir, temperature, top_p, top_k, min_p, max_length, 
                          max_new_tokens, batch_size, multi_gpu):  
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU is available and being used")
    else:
        raise NotImplementedError("Transformers evaluation currently requires GPU support.")
    
    # load model, potentially with LoRA weights
    # load tokenizer
    tokenizer = None
    
    if lora_path is None:
        if model == "meta-llama/Llama-4-Scout-17B-16E-Instruct":
            if multi_gpu:
                model = Llama4ForCausalLM.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct", dtype=torch.bfloat16, tp_plan="auto",
                                                        attn_implementation="flash_attention_2")
                
                
                print(model._tp_plan)
            else:
                model = Llama4ForCausalLM.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct", dtype=torch.bfloat16,
                                                        attn_implementation="flash_attention_2")
                print(model._tp_plan)
            model.to(device)
            
            tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct")
        elif model == "ibm-granite/granite-4.0-h-tiny":
            if multi_gpu:
                model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-tiny", dtype=torch.bfloat16, tp_plan="auto",
                                                        attn_implementation="flash_attention_2")
                print(model._tp_plan)
            else:
                model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-tiny", dtype=torch.bfloat16,
                                                      attn_implementation="flash_attention_2")
  
            model.to(device)
            
            tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-h-tiny")
            
        elif model == "openai/gpt-oss-20b":
            if multi_gpu:
                raise NotImplementedError("Multi-GPU not implemented for GPT-OSS-20B yet.")
            model = AutoModelForCausalLM.from_pretrained("openai/gpt-oss-20b", attn_implementation="flash_attention_2")
            model.to(device)
            
            tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
        else:
            raise NotImplementedError("Unsupported model for transformers evaluation: {}".format(model))
    else:
        if model == "meta-llama/Llama-4-Scout-17B-16E-Instruct":
            if multi_gpu:
                model = Llama4ForCausalLM.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct", dtype=torch.bfloat16, tp_plan="auto",
                                                        attn_implementation="flash_attention_2")
                print(model._tp_plan)
            else:
                model = Llama4ForCausalLM.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct", dtype=torch.bfloat16,
                                                        attn_implementation="flash_attention_2")

            model = PeftModel.from_pretrained(model=model, model_id=lora_path)
            
            model.to(device)
    
            tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-4-Scout-17B-16E-Instruct")
        elif model == "ibm-granite/granite-4.0-h-tiny":
            if multi_gpu:
                model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-tiny", dtype=torch.bfloat16, tp_plan="auto",
                                                        attn_implementation="flash_attention_2")
                print(model._tp_plan)
            else:
                model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-4.0-h-tiny", dtype=torch.bfloat16,
                                                      attn_implementation="flash_attention_2")
            model = PeftModel.from_pretrained(model=model, model_id=lora_path)
            
            model.to(device)
    
            tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-4.0-h-tiny")
        elif model == "openai/gpt-oss-20b":
            if multi_gpu:
                raise NotImplementedError("Multi-GPU not implemented for GPT-OSS-20B yet.")
            model = AutoModelForCausalLM.from_pretrained("openai/gpt-oss-20b", attn_implementation="flash_attention_2")
            model = PeftModel.from_pretrained(model=model, model_id=lora_path)
            
            model.to(device)
    
            tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
        else:
            raise NotImplementedError("Unsupported model for transformers evaluation: {}".format(model))
        
    # load data
    print("Loading reasoning data")
    data = load_from_disk(data)

    input_list = []
    sample_ids = []
    file_prefixes = []
    dataset = []
    src_lang = []
    tgt_lang = []
    tgt = []

    print("Saving prompts")
    for i in tqdm.tqdm(range(len(data))):
        input_list.append(data[i]["src"])
        sample_ids.append(data[i]["id"])
        dataset.append(data[i]["dataset"])
        src_lang.append(data[i]["src_lang"])
        tgt_lang.append(data[i]["tgt_lang"])
        tgt.append(data[i]["tgt"])

        file_prefix = output_dir

        file_prefixes.append(file_prefix)
    
    # generate responses
    # save outputs
    print("Generating responses")
    
    outputs = []
    
    for i in tqdm.tqdm(range(0, len(input_list), batch_size)):
        batch_inputs = input_list[i:i + batch_size]
        
        inputs = tokenizer(batch_inputs, return_tensors="pt", padding=True, truncation=True, 
                            max_length=max_length)

        inputs = inputs.to(device)
        
        generate_ids = None
        
        if top_k == -1:
            # https://huggingface.co/blog/how-to-generate
            # deactivate top_k by setting to 0 with transformers backend
            top_k = 0
            
        do_sample = True
        generate_ids = None
        if temperature == 0:
            do_sample = False
            
            print("Using greedy decoding (temperature=0)")
            
            generate_ids = model.generate(inputs.input_ids, 
                                            do_sample=do_sample,
                                            max_new_tokens=max_new_tokens)

        else:
            generate_ids = model.generate(inputs.input_ids, 
                                            do_sample=do_sample,
                                            temperature=temperature,
                                            top_p=top_p,
                                            top_k=top_k,
                                            min_p=min_p,
                                            max_new_tokens=max_new_tokens)
        
        batch_outputs = tokenizer.batch_decode(generate_ids, 
                                            skip_special_tokens=True, 
                                            clean_up_tokenization_spaces=False)
        
        outputs.extend(batch_outputs)
        
    chats = [""]*len(outputs)  # placeholder, not used in this context
    
    save_outputs(input_list, chats, outputs, sample_ids, file_prefixes, dataset, src_lang, tgt_lang, tgt)
    
def main(model: str, lora_path: str, data: str, temperature: float, top_p: float, top_k: int, min_p: float, 
         max_length: int, max_new_tokens: int, output_dir: str, use_vllm: bool, batch_size: int, multi_gpu: bool,
         dataset: str, language: str, instruction_language: str = None):
    if dataset not in ["globalmmlu", "macaron", "global-piqa-nonparallel"]:
        raise ValueError("Unsupported dataset: {}. Choose from: globalmmlu, macaron, global-piqa-nonparallel".format(dataset))
    if dataset == "globalmmlu" and data is None:
        raise ValueError("Data path must be provided for globalmmlu dataset.")
    if dataset == "macaron" and language is None:
        raise ValueError("Language must be specified for macaron dataset.")
    if dataset == "global-piqa-nonparallel" and language is None:
        raise ValueError("Language must be specified for global-piqa-nonparallel dataset.")
    if instruction_language is not None:
        if dataset != "global-piqa-nonparallel":
            raise ValueError("--instruction_language is only supported for global-piqa-nonparallel.")
        validate_instruction_language(instruction_language, language)

    print("Loading model and tokenizer")
    
    if use_vllm:
        print("Using vLLM backend for evaluation")
        print("Warning: Ignoring max_length parameter for vLLM evaluation. This option is available mainly for efficient inference when directly using transformers backend.")
        
        if dataset == "globalmmlu":
            evaluate_vllm_gmmlu(lora_path, model, data, output_dir, temperature, top_p, top_k, min_p, max_new_tokens)
        elif dataset == "macaron":
            evaluate_vllm_macaron(lora_path, model, language, output_dir, temperature, top_p, top_k, min_p, max_new_tokens)
        elif dataset == "global-piqa-nonparallel":
            evaluate_vllm_global_piqa_nonparallel(lora_path, model, language, output_dir, temperature, top_p, top_k, min_p, max_new_tokens,
                                                  instruction_language=instruction_language)
    else:
        evaluate_transformers(lora_path, model, data, output_dir, temperature, top_p, top_k, min_p, max_length, 
                              max_new_tokens, batch_size, multi_gpu)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model on reasoning prompts.")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the fine-tuned model.')
    parser.add_argument('--lora_path', type=str, default=None, help='Path to the LoRA weights (if applicable).')
    parser.add_argument('--data_path', type=str, required=False, help='Path to the reasoning data.')
    parser.add_argument("--language", type=str, required=False, help="Language to evaluate on (for Macaron dataset)")
    parser.add_argument("--temperature", type=float, required=True, help="Temperature for sampling")
    parser.add_argument("--top_p", type=float, required=True, help="Top-p for nucleus sampling")
    parser.add_argument("--top_k", type=int, default=-1, help="Top-k for sampling")
    parser.add_argument("--min_p", type=float, default=0.0, help="Min-p for sampling (if supported)")
    parser.add_argument("--max_length", type=int, required=False, help="Maximum number of tokens to truncate to in input sequences")
    parser.add_argument("--max_new_tokens", type=int, required=True, help="Maximum number of tokens to generate")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--vllm", action='store_true', help="Use vLLM backend for evaluation")
    parser.add_argument("--batch_size", type=int, required=False, help="Batch size for transformers evaluation")
    parser.add_argument("--multi_gpu", action='store_true', help="Use multiple GPUs for evaluation (if applicable)")
    parser.add_argument("--dataset", type=str, required=True, help="Choose from: globalmmlu, macaron, global-piqa-nonparallel")
    parser.add_argument("--instruction_language", type=str, default=None,
                        help="Translate the Global PIQA prompt instructions into this language (must equal --language). "
                             "Default: the original English instructions.")

    args = parser.parse_args()

    main(model=args.model_path, lora_path=args.lora_path, data=args.data_path, temperature=args.temperature, 
         top_p=args.top_p, top_k=args.top_k, min_p=args.min_p, max_length=args.max_length,
         max_new_tokens=args.max_new_tokens, output_dir=args.output_dir, use_vllm=args.vllm,
         batch_size=args.batch_size, multi_gpu=args.multi_gpu, dataset=args.dataset, language=args.language,
         instruction_language=args.instruction_language)