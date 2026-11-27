# Usage: python evaluate_bbeh.py --model <model> --outdir <output_directory> --temperature <temperature> --top_p <top_p> --top_k <top_k> --max_tokens <max_tokens> --debug
import argparse
from huggingface_hub import hf_hub_download
import json
import os
import tqdm
from vllm import LLM, SamplingParams
from tokenizer_utils import load_tokenizer, vllm_tokenizer_kwargs, assert_llm_tokenizer_lossless

CACHE_DIR = os.path.expandvars("${HF_HOME}")  # Set your Hugging Face home directory

DATA = "data/bbeh_data.json"

# see appendix of original BBEH paper: https://arxiv.org/pdf/2502.19187
SUFFIX = """Think step by step, and when you provide the final answer, please use the prefix "The answer is:" \
without any modification, and provide the answer directly, with no formatting, no bolding, and \
no markup. For instance: "The answer is: 42" or "The answer is: yes". If the question is multiple \
choice with a single correct answer, the final answer must only be the letter corresponding to \
the correct answer. For example, "The answer is: (a).\"""" 

SYSTEM_PROMPT = """# HOW YOU SHOULD THINK AND ANSWER

First draft your thinking process (inner monologue) until you arrive at a response. Format your response using Markdown, and use LaTeX for any mathematical equations.

Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a self-contained response."""

def make_prompt(question_txt):
    prompt = ""

    prompt += question_txt
    prompt += "\n\n"
    prompt += SUFFIX

    return prompt

def load_model(model):
    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    # https://docs.vllm.ai/en/latest/api/vllm/config.html#vllm.config.ModelConfig.max_model_len
    llm = LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus,
              **vllm_tokenizer_kwargs(model))
    assert_llm_tokenizer_lossless(llm)
    return llm

def load_system_prompt() -> dict:

    index_begin_think = SYSTEM_PROMPT.find("[THINK]")
    index_end_think = SYSTEM_PROMPT.find("[/THINK]")

    return {
        "role": "system",
        "content": [
            {"type": "text", "text": SYSTEM_PROMPT[:index_begin_think]},
            {
                "type": "thinking",
                "thinking": SYSTEM_PROMPT[
                    index_begin_think + len("[THINK]") : index_end_think
                ],
                "closed": True,
            },
            {
                "type": "text",
                "text": SYSTEM_PROMPT[index_end_think + len("[/THINK]") :],
            },
        ],
    }

def get_response(model_str, model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens):
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "Qwen/Qwen3-30B-A3B-Thinking-2507":
        # inputs are formatted identically to DeepSeek models
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "ibm-granite/granite-4.0-h-tiny":
        # inputs are formatted identically to DeepSeek models
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "Qwen/Qwen3-8B":
        # inputs are formatted identically to DeepSeek models
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "microsoft/Phi-4-reasoning":
        # inputs are formatted identically to DeepSeek models
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "openai/gpt-oss-20b":
        # inputs are formatted identically to DeepSeek models
        return get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "mistralai/Ministral-3-14B-Reasoning-2512":
        return get_response_ministral(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    elif model_str == "google/gemma-3-12b-it":
        return get_response_gemma(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_gemma(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens):
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, top_p=top_p, top_k=top_k,
                                     min_p=min_p)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": [{"type": "text", "text": input}]}
        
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
    ))

def get_response_ministral(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens):
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens, top_p=top_p, top_k=top_k,
                                     min_p=min_p)

    system_prompt = load_system_prompt()
    
    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        conversation.append(system_prompt)
        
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
    ))

def get_response_deepseek_distill(model, tokenizer, inputs, temperature, top_p, top_k, min_p, max_new_tokens):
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
    ))

def load_from_json(file_path):
    with open(file_path, "r", encoding="utf8") as f:
        data = json.load(f)

    return data

def main(model_dir, output_dir, temperature, top_p, top_k, max_tokens, debug=False):
    print("Loading model and tokenizer")
    llm = load_model(model_dir)
    tokenizer = load_tokenizer(model_dir)

    print("Loading data from JSON")
    data = load_from_json(DATA)
    print("Loaded {} examples".format(len(data["examples"])))
    
    input_list = []
    sample_ids = []
    file_prefixes = []

    print("Saving prompts")
    for i, ex in tqdm.tqdm(enumerate(data["examples"])):
        input_list.append(make_prompt(ex["input"]))
        sample_ids.append(i)

        file_prefix = output_dir

        file_prefixes.append(file_prefix)

        if debug:
            break

    print("Generating responses")
    
    inputs, outputs = get_response(model_dir, llm, tokenizer, input_list, temperature=temperature, top_p=top_p, top_k=top_k, 
                                   max_tokens=max_tokens, min_p=0.0)

    # save outputs, including prompts
    save_outputs(input_list, inputs, outputs, sample_ids, file_prefixes)

def save_outputs(prompts, inputs, outputs, sample_ids, output_dir):
    # https://docs.vllm.ai/en/latest/models/generative_models.html?h=llm.chat#llmchat
    # "input" includes special chat formatting
    # "prompt" is the raw text prompt without chat formatting
    for prompt, input, output, id, path in tqdm.tqdm(zip(prompts, inputs, outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
        # save the output to a file
        # use the sample_id as the filename
        txt = ""
        if type(output) is not str:
            txt = output.outputs[0].text
        else:
            txt = output

        if not os.path.exists(path):
            os.makedirs(path)
            
        with open(f"{path}/{id}.json", "w", encoding="utf8") as f:
            json.dump({"prompt": prompt, "input": input, "content": txt}, f, ensure_ascii=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MMLU Prox Lite")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--debug", action="store_true", help="Debug mode, prints additional information")
    parser.add_argument("--temperature", type=float, default=0, help="Temperature for sampling (default: 0)")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p for nucleus sampling (default: 0.95)")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k for sampling (default: 50)")
    parser.add_argument("--max_tokens", type=int, default=32768, help="Maximum number of tokens to generate (default: 32768)")
    args = parser.parse_args()

    main(
        model_dir=args.model,
        output_dir=args.outdir,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        debug=args.debug
    )