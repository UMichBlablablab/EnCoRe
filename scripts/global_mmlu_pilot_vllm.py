# global_mmlu_pilot_vllm.py
# for evaluating models which are compatible with vLLM
import argparse
from datasets import load_dataset
import global_mmlu_pilot
import json
import os
import pandas as pd
import pickle
import sys
import torch
import tqdm
from vllm import LLM, SamplingParams

CACHE_DIR = "YOUR_HUGGINGFACE_HOME"  # Set your Hugging Face home directory
MODELS = "YOUR_HUGGINGFACE_MODELS"  # Set your Hugging Face models directory
PROMPTS = "data/MMLU subject translations - all.csv"

os.environ["TRANSFORMERS_CACHE"] = "YOUR_HUGGINGFACE_HOME"  # Set your Hugging Face home directory
os.environ["HF_HOME"] = "YOUR_HUGGINGFACE_HOME"  # Set your Hugging Face home directory
os.environ["HF_DATASETS_CACHE"] = "YOUR_HUGGINGFACE_HOME"  # Set your Hugging Face home directory
os.environ["HF_TOKEN"] = "YOUR_HUGGINGFACE_TOKEN"  # Set your Hugging Face token

def get_response(model_str, model, inputs):
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-70B":
        return get_response_deepseek_r1_distill_llama_70b(model, inputs)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B":
        return get_response_deepseek_r1_distill_qwen_1_5b(model, inputs)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_deepseek_r1_distill_qwen_7b(model, inputs)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_deepseek_r1_distill_llama_8b(model, inputs)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B":
        return get_response_deepseek_r1_distill_qwen_14b(model, inputs)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B":
        return get_response_deepseek_r1_distill_qwen_32b(model, inputs)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_deepseek_r1_distill_llama_70b(model, inputs):
    # max_tokens – Maximum number of tokens to generate per output sequence
    # for DeepSeek this is 32K (for CoT) + 4k (for final response after CoT) = 36K
    sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=32768)

    conversations = [[{"role": "user", "content": input}] for input in inputs]

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return model.chat(
            conversations,
            sampling_params,
    )

def get_response_deepseek_r1_distill_qwen_32b(model, inputs):
    # max_tokens – Maximum number of tokens to generate per output sequence
    # https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
    sampling_params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=32768)

    conversations = [[{"role": "user", "content": input}] for input in inputs]

    return model.chat(
            conversations,
            sampling_params,
    )

def get_response_deepseek_r1_distill_qwen_7b(model, inputs):
    conversations = [[{"role": "user", "content": input}] for input in inputs]

    # see here for sampling parameteres: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    sampling_params = SamplingParams(max_tokens=32768, temperature=1.0, top_p=1.0)
    outputs = model.chat(conversations, sampling_params=sampling_params)

    return outputs

def get_response_deepseek_r1_distill_qwen_1_5b(model, inputs):
    conversations = [[{"role": "user", "content": input}] for input in inputs]

    # see here for sampling parameteres: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    sampling_params = SamplingParams(max_tokens=32768, temperature=1.0, top_p=1.0)
    outputs = model.chat(conversations, sampling_params=sampling_params)

    return outputs

def get_response_deepseek_r1_distill_llama_8b(model, inputs):
    conversations = [[{"role": "user", "content": input}] for input in inputs]

    # see here for sampling parameteres: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    sampling_params = SamplingParams(max_tokens=32768, temperature=1.0, top_p=1.0)
    outputs = model.chat(conversations, sampling_params=sampling_params)

    return outputs

def get_response_deepseek_r1_distill_qwen_14b(model, inputs):
    conversations = [[{"role": "user", "content": input}] for input in inputs]

    # see here for sampling parameteres: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    sampling_params = SamplingParams(max_tokens=32768, temperature=1.0, top_p=1.0)
    outputs = model.chat(conversations, sampling_params=sampling_params)

    return outputs

def save_outputs(outputs, sample_ids, output_dir):
    for output, id, path in tqdm.tqdm(zip(outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
        # save the output to a file
        # use the sample_id as the filename
        txt = output.outputs[0].text

        id = id.split("/")[-1]

        with open(f"{path}/{id}.json", "w", encoding="utf8") as f:
            json.dump({"content": txt}, f, ensure_ascii=False)

def load_model(model):
    print("Loading model: ", model)

    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    print("Using the following GPUs: ", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    return LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus)

def construct_prompt(example, subjects, language, reasoning_traces):
    reasoning_traces = reasoning_traces.loc[(reasoning_traces["sample_id"] == example["sample_id"]) &
                                            (reasoning_traces["language"] == language)]
    
    if len(reasoning_traces) == 0:
        example["prompt"] = ""
    else:
        PREFIX_TEMPLATES = {"en": "The following are multiple choice questions (with answers) about {}.",
                    "zh": "以下是关于{}的单项选择题（附答案）。",}
        POSTFIX_TEMPLATES = {"en": "Please reason step by step, and put your final answer within \\boxed{}.",
                            "zh": "请通过逐步推理来解答问题，并把最终答案放置于\\boxed{}中。",}

        subject = subjects[language][example["subject"]]
        
        prefix = PREFIX_TEMPLATES[language].format(subject)
        prompt = prefix + "\n"
        prompt += example["question"] + "\n"
        prompt += "(A) " + example["option_a"] + "\n"
        prompt += "(B) " + example["option_b"] + "\n"
        prompt += "(C) " + example["option_c"] + "\n"
        prompt += "(D) " + example["option_d"] + "\n"
        prompt += POSTFIX_TEMPLATES[language] + "\n"
        prompt += "<think>" + "\n"
        prompt += reasoning_traces["translated_reasoning"].values[0] + "\n"
        prompt += "</think>\n\n"

        example["prompt"] = prompt

    return example

"""
    {'sample_id': 'astronomy/test/58', 
    'subject': 'astronomy', 
    'subject_category': 'STEM', 
    'question': 'When traveling north from the United States into Canada you’ll see the North Star (Polaris) getting _________.', 
    'option_a': 'Brighter', 'option_b': 'Dimmer', 'option_c': 'Higher in the sky', 'option_d': 'Lower in the sky', 'answer': 'C', 
    'required_knowledge': "['regional', 'regional', 'regional', 'regional']", 'time_sensitive': "['No', 'No', 'No', 'No']", 
    'reference': "[{'end': 55, 'label': 'Geographic', 'score': None, 'start': 5}, {'end': 43, 'label': 'Geographic', 'score': None, 
    'start': 30}, {'end': 55, 'label': 'Geographic', 'score': None, 'start': 5}, {'end': 43, 'label': 'Geographic', 'score': None, 
    'start': 30}]", 'culture': '[]', 'region': "['North America', 'North America', 'North America', 'North America']", 
    'country': "['United States of America (USA)', 'United States of America (USA)', 'United States of America (USA)', 
    'United States of America (USA)']", 'cultural_sensitivity_label': 'CS', 'is_annotated': True, 'prompt': 'When traveling north 
    from the United States into Canada you’ll see the North Star (Polaris) getting _________.\n(A)Brighter\n(B)Dimmer\n(C)Higher 
    """

def main(languages, output_dir, model_dir, reasoning_traces):
    llm = load_model(model_dir)

    # load SUBJECTS as pandas dataframe and then convert to dictionary
    # PROMPTS has raw, en, zh, Validated, and Original fields
    # SUBJECTS is a dictionary with keys as languages and values as dictionaries
    # the nested dictionaries have keys as subjects and values as translations
    # {"en": {"abstract_algebra": "abstract algebra" . . . }}
    subjects_df = pd.read_csv(PROMPTS)
    subjects = {"en": dict(zip(subjects_df["raw"], subjects_df["en"])),
                "zh": dict(zip(subjects_df["raw"], subjects_df["zh"]))}
    
    # load dataset splits by language
    splits_by_lang = dict()

    for language in languages:
        print("Loading {} split".format(language))
        
        splits_by_lang[language] = load_dataset("CohereForAI/Global-MMLU-Lite", language)
        
        if reasoning_traces:
            reasoning_traces_df = pd.read_csv(reasoning_traces)
            splits_by_lang[language]["test"] = splits_by_lang[language]["test"].map(construct_prompt, fn_kwargs={"language": language, "subjects": subjects, "reasoning_traces": reasoning_traces_df})
        else:
            splits_by_lang[language]["test"] = splits_by_lang[language]["test"].map(global_mmlu_pilot.construct_prompt, fn_kwargs={"language": language,
                                                                                                                                    "subjects": subjects})

        input_list = []
        sample_ids = []
        file_prefixes = []

        print("Saving prompts for {} split".format(language))
        for ex in tqdm.tqdm(splits_by_lang[language]["test"]):
            if ex["prompt"] == "":
                continue
            
            file_prefix = ""

            if reasoning_traces:
                file_prefix = os.path.join(output_dir, language, os.path.dirname(ex['sample_id']), "translated_reasoning")
            else:
                file_prefix = os.path.join(output_dir, language, os.path.dirname(ex['sample_id']))

            if not os.path.exists(file_prefix):
                os.makedirs(file_prefix)

            file_prefixes.append(file_prefix)

            # check if the file already exists
            # if it does, skip the example
            # if not, save the prompt and get the response
            # and save the response
            if not os.path.exists("{}/{}.txt".format(file_prefix, ex['sample_id'].split("/")[-1])):
                try:
                    global_mmlu_pilot.save_prompt(ex["prompt"], "{}/{}.txt".format(file_prefix, ex['sample_id'].split("/")[-1]))
                except Exception as e:
                    print(f"Failed to save prompt for {ex['sample_id']}: {e}")

            input_list.append(ex["prompt"])
            sample_ids.append(ex["sample_id"])

        print("Generating responses for {} split".format(language))
        outputs = get_response(model_dir, llm, input_list)
    
        # save outputs
        save_outputs(outputs, sample_ids, file_prefixes)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Global MMLU Pilot")
    # add argument that takes list of language splits to process
    parser.add_argument("--languages", nargs="+", help="List of language splits to process, e.g. --languages en zh")
    parser.add_argument("--output_dir", type=str, help="Output directory to save prompts and responses")
    parser.add_argument("--model_dir", type=str, help="HF directory of the model to use for generation")
    parser.add_argument("--reasoning_traces", type=str, help="Path to reasoning traces file", required=False)
    args = parser.parse_args()

    main(args.languages, args.output_dir, args.model_dir, args.reasoning_traces)
    
