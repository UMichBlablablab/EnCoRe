# lid.py
# Input file formatted as ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en.jsonl
# Minimally, each example must have fields: thinking
# Otherwise, script automatically detects "content" field containing both thinking and answer

# Required fields to run LID task:
# "thinking" or "content" (if "thinking" not present, will parse "content" into "thinking" and "answer")
# "id" (unique identifier for each example, used for saving outputs)

import argparse
from datasets import load_dataset, Dataset
import json
import math
import os
import prompt_global_mmlu
import tqdm
from transformers import AutoTokenizer
from utils import add_question_data, add_subject, filter_correct, filter_ids
from vllm import SamplingParams

QWEN35CHAT = os.path.expandvars("${CSR_ROOT}/scripts/chat_template.jinja.txt")


def shard_items(items, num_shards, shard_index):
    """Return the contiguous slice of `items` assigned to shard `shard_index` of
    `num_shards`, so a single large input can be split across Slurm array tasks.
    With num_shards=1 (the default), returns `items` unchanged. Any remainder from
    an uneven split is distributed one-per-shard starting from shard 0, so no
    shard is empty unless num_shards > len(items)."""
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index ({shard_index}) must be in [0, num_shards) where num_shards={num_shards}")

    if num_shards == 1:
        return items

    n = len(items)
    base, remainder = divmod(n, num_shards)
    start = shard_index * base + min(shard_index, remainder)
    end = start + base + (1 if shard_index < remainder else 0)
    return items[start:end]


def lid_output_filename(num_shards, shard_index):
    """lid-outputs.jsonl unsharded (matches pre-sharding behavior exactly), or
    lid-outputs.shard{i}of{n}.jsonl per shard -- concatenate the shards before
    running postprocess_lid.py."""
    if num_shards == 1:
        return "lid-outputs.jsonl"
    return f"lid-outputs.shard{shard_index}of{num_shards}.jsonl"

LANGUAGE2CODE = {
        "Amharic": "am",
        "Arabic": "ar",
        "Bengali": "bn",
        "Burmese": "my",
        "Czech": "cs",
        "German": "de",
        "Greek": "el",
        "English": "en",
        "Filipino": "fil",
        "French": "fr",
        "Hausa": "ha",
        "Hebrew": "he",
        "Hindi": "hi",
        "Igbo": "ig",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Kyrgyz": "ky",
        "Korean": "ko",
        "Lithuanian": "lt",
        "Malagasy": "mg",
        "Malay": "ms",
        "Nepali": "ne",
        "Dutch": "nl",
        "Chichewa": "ny",
        "Persian": "fa",
        "Polish": "pl",
        "Portuguese": "pt",
        "Romanian": "ro",
        "Russian": "ru",
        "Sinhala": "si",
        "Shona": "sn",
        "Somali": "so",
        "Spanish": "es",
        "Serbian": "sr",
        "Swahili": "sw",
        "Swedish": "sv",
        "Telugu": "te",
        "Thai": "th",
        "Turkish": "tr",
        "Ukrainian": "uk",
        "Vietnamese": "vi",
        "Yoruba": "yo",
        "Chinese": "zh",
    }

CODE2LANGUAGE = {v: k for k, v in LANGUAGE2CODE.items()}

# Global PIQA Nonparallel (and other FLORES-formatted datasets) carry a
# "<lang>_<script>" language code (e.g. "zsm_latn") rather than ISO 639-1.
FLORES2CODE = {
        "amh_ethi": "am",
        "eng_latn": "en",
        "hin_deva": "hi",
        "ibo_latn": "ig",
        "ind_latn": "id",
        "swh_latn": "sw",
        "yor_latn": "yo",
        "zsm_latn": "ms",
    }

def strip_all_lines(text: str) -> str:
    return "\n".join([line.strip() for line in text.split("\n")])

def dict2str(d: dict) -> str:
    s = "{"
    s += "\n"
    for k, v in d.items():
        s += f'    "{k}": "{v}",\n'
    s += "}"
    return s

def score_accuracy(example: dict):
    prompt = f"""
    Your task is to score the accuracy of the code-switching in the following text on a scale from 1 to 3, where 1 is the lowest and 3 is the highest. Accuracy measures whether the code-switched terms are used correctly.

    Text to score:
    
    ```
    {example["thinking"]}
    ```
    
    Use the following rubric to guide your scoring. The rubric is formatted as "<score>. <description>":
    
    1. Low Accuracy: Code-switched terms are incorrect or inappropriate.
    2. Moderate Accuracy: Most code-switched terms are appropriate but with minor mistakes.
    3. High Accuracy: Code-switched terms are accurate and appropriately used.
    
    Respond with only your score in the following format: <score>
    """.strip()
    
    example["accuracy_prompt"] = strip_all_lines(prompt)
    
    return example

def score_fluency(example: dict):
    prompt = f"""
    Your task is to score the fluency of the code-switching in the following text on a scale from 1 to 3, where 1 is the lowest and 3 is the highest. Fluency measures how natural and easy to understand the text is, considering grammar, syntax, and the smooth integration of code-switching.

    Text to score:
    
    ```
    {example["thinking"]}
    ```
    
    Use the following rubric to guide your scoring. The rubric is formatted as "<score>. <description>":
    
    1. Low Fluency: The text is difficult to understand, awkward, or features poor grammar or syntax; or, the code-switching disrupts the flow of the text.
    2. Moderate Fluency: The text is understandable but may have awkward or unnatural phrasing, grammar and syntax is acceptable, and code-switching is somewhat smooth but not perfectly integrated.
    3. High Fluency: The text is natural and easy to understand; grammar and syntax are good; and code-switching is smooth and seamless, enhancing the sentence flow.
    
    Respond with only your score in the following format: <score>
    """.strip()
    
    example["fluency_prompt"] = strip_all_lines(prompt)
    
    return example

def score_translation(example: dict):
    prompt = f"""
    Your task is to determine whether the following text uses code-switching between multiple languages for the purpose of translating content in one language into another language, in order to better understand the meaning.

    Text to score:
    
    ```
    {example["thinking"]}
    ```
    
    Use the following rubric to guide your scoring. The rubric is formatted as "<score>. <description>":
    
    0. No Translation: The text does not involve translation between languages; it may involve code-switching for other purposes, but not for translation.
    1. Yes Translation: The text involves code-switching specifically for the purpose of translating content from one language to another to aid understanding.
    
    Respond with only your score in the following format: <score>
    """.strip()
    
    example["translation_prompt"] = strip_all_lines(prompt)
    
    return example

def score_lexical_retention(example:dict) -> str:
    prompt = f"""
    Below are a question and a response to the question:
    
    Question:
    
    ```
    {example["prompt"]}
    ```
    
    Response:
    
    ```
    {example["thinking"]}
    ```
    
    Your task is to determine whether the response to the question above retains words/phrases from the question in the original language of the question.

    Use the following rubric to guide your scoring. The rubric is formatted as "<score>. <description>":
    
    0. No: The response to the question above does not retain words/phrases from the question in the original language of the question.
    1. Yes: The response to the question above does retain words/phrases from the question in the original language of the question.
    
    Respond with only your score in the following format: <score>
    """.strip()
    
    example["lexical_retention_prompt"] = strip_all_lines(prompt)
    
    return example

def get_word_lid(example: dict, lang1: str, lang2: str):
    prompt = f"""
    ```
    {example["thinking"]}
    ```
    Label each word in the text above with its language: lang1 for {lang1}, lang2 for {lang2}, or other.
    Format: [ word | tag ].
    """.strip()

    example["word_lid_prompt"] = strip_all_lines(prompt)
    
    return example

def get_languages(example: dict):
    lid_dict = {}

    language = FLORES2CODE.get(example["language"], example["language"])

    if language == "en":
        lid_dict = {"English": "en"}
    elif language in CODE2LANGUAGE:
        lid_dict = {"English": "en",
                    CODE2LANGUAGE[language]: language}
    elif language in LANGUAGE2CODE:
        lid_dict = {"English": "en",
                    language: LANGUAGE2CODE[language]}
    else:
        raise ValueError(f"Unrecognized language code: {example['language']}")
    
    language_codes = dict2str(lid_dict)
    
    prompt = f"""
    Identify the languages that appear in the following text:
    
    ```
    {example["sentence"]}
    ```

    Use the following language codes. The language codes are provided in the format "<language_name>: <language_code>":
    
    ```
    {language_codes}
    ```

    If you identify a language that is not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    
    Return your answer as a list in the following format: "<language_code1>, <language_code2>, ..."
    
    If you are unable to identify any of the languages in the provided text, return "None"
    """.strip()

    example["lid_prompt"] = strip_all_lines(prompt)
    
    return example

def get_improved_mt(example: dict, language: str):
    prompt = f"""
    Source: {example["src_sentence"]}
    Translation: {example["mt_sentence"]}
    Please give me a better {language} translation without any explanation.
    """.strip()

    example["improved_mt_prompt"] = strip_all_lines(prompt)
    
    return example

def get_improved_mt_refine_random(example: dict, language: str):
    prompt = f"""
    Source: {example["src_sentence"]}
    Bad translation: {example["mt_sentence"]}
    Please give me a better {language} translation without any explanation.
    """.strip()

    example["improved_mt_prompt"] = strip_all_lines(prompt)
    
    return example

def build_output(example):
    example["output"] = example["thinking"] + "</think>" + example["answer"]
    return example

def read_text_file(filepath: str) -> str:
    with open(filepath, 'r') as f:
        return f.read()
    
def get_response_gemma(model, tokenizer, inputs, temp, top_p, max_toks, top_k, min_p, model_str, presence_penalty=None, repetition_penalty=None):
    kwargs = {"temperature": temp, "top_p": top_p}
    if max_toks is not None:
        kwargs["max_tokens"] = max_toks
    if top_k is not None:
        kwargs["top_k"] = top_k
    if min_p is not None:
        kwargs["min_p"] = min_p
    if presence_penalty is not None:
        kwargs["presence_penalty"] = presence_penalty
    if repetition_penalty is not None:
        kwargs["repetition_penalty"] = repetition_penalty

    sampling_params = SamplingParams(**kwargs)
    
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
                        tokenize=False)
        
        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,))
        
def get_response_qwen3(model, tokenizer, inputs, temp, top_p, max_toks, top_k, min_p, model_str, presence_penalty=None, repetition_penalty=None):
    kwargs = {"temperature": temp, "top_p": top_p}
    if max_toks is not None:
        kwargs["max_tokens"] = max_toks
    if top_k is not None:
        kwargs["top_k"] = top_k
    if min_p is not None:
        kwargs["min_p"] = min_p
    if presence_penalty is not None:
        kwargs["presence_penalty"] = presence_penalty
    if repetition_penalty is not None:
        kwargs["repetition_penalty"] = repetition_penalty

    sampling_params = SamplingParams(**kwargs)
    
    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    
    if model_str.startswith("Qwen/Qwen3.5"):
        print("Using Qwen3.5 chat template with thinking disabled for LID task")
        tokenizer.chat_template = read_text_file(QWEN35CHAT)
        
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        conversations.append(conversation)

        prompt = ""
        
        if model_str.startswith("Qwen/Qwen3.5"):
            
            prompt = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = tokenizer.apply_chat_template(
                            conversation,
                            tokenize=False)
        
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    if model_str.startswith("Qwen/Qwen3.5"):
        print("Using Qwen3.5 chat template with thinking disabled for LID task")
        outputs = model.generate(prompts, sampling_params)
        
        return (prompts, outputs)
    else:
        return (prompts, model.chat(
                conversations,
                sampling_params,))

def parse_content(example, model: str) -> tuple[str, str]:
    # split on first occurrence of </think>
    think_token = ""
    split_token = ""
    if model in {"deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-8B", "microsoft/Phi-4-reasoning", "Qwen/Qwen3-Next-80B-A3B-Thinking"}:
        think_token = "<think>"
        split_token = "</think>"
    else:
        raise ValueError(f"Unrecognized model: {model}")
    
    if split_token in example["content"]:
        parts = example["content"].split(split_token, 1)
        thinking = parts[0].replace(think_token, "").strip()
        answer = parts[1].strip()
    else:
        answer = example["content"].strip()
        thinking = ""
        
    example["thinking"] = thinking
    example["answer"] = answer
    
    return example

def get_sentences(batch: dict, field: str):
    # Expand each example into many examples, one per sentence
    out = {
        "sentence": [],
        "formatting": [],
        "formatting_idxs": [],
        "prompt": [],
        "thinking": [],
        "input": [],
        "answer": [],
        "content": [],
        "dataset": [],
        "src_lang": [],
        "tgt_lang": [],
        "tgt": [],
        "language": [],
        "id": [],
        "score": [],
        "source_file": [],
    }
    
    for ex_i, text in enumerate(batch[field]):
        sentences = text.split("\n") 
    
        for sent_i, s in enumerate(sentences):
            
            if (s.strip() == "") or (not any(c.isalpha() for c in s)):
                out["formatting"].append(s)
                out["formatting_idxs"].append(sent_i)
                out["sentence"].append("")
            else:
                out["sentence"].append(s)
                out["formatting"].append("")
                out["formatting_idxs"].append(-1)
            
            out["prompt"].append(batch["prompt"][ex_i])
            out[field].append(batch[field][ex_i])
            out["input"].append(batch["input"][ex_i])
            out["answer"].append(batch["answer"][ex_i])
            
            out["content"].append(batch.get("content", [None] * len(batch[field]))[ex_i])
            out["dataset"].append(batch.get("dataset", [None] * len(batch[field]))[ex_i])
            out["src_lang"].append(batch.get("src_lang", [None] * len(batch[field]))[ex_i])
            out["tgt_lang"].append(batch.get("tgt_lang", [None] * len(batch[field]))[ex_i])
            out["tgt"].append(batch.get("tgt", [None] * len(batch[field]))[ex_i])
            out["language"].append(batch.get("language", [None] * len(batch[field]))[ex_i])
            out["id"].append(batch.get("id", [None] * len(batch[field]))[ex_i])
            out["score"].append(batch.get("score", [None] * len(batch[field]))[ex_i])
            out["source_file"].append(batch.get("source_file", [None] * len(batch[field]))[ex_i])
    return out

def get_mt_sentences(batch: dict, field: str):
    out = {}
    
    # Add sentence-specific fields
    out["mt_sentence"] = []
    out["src_sentence"] = []
    out["sentence_idx"] = []
    out["formatting"] = []
    out["formatting_idxs"] = []
    out["id"] = []
    for ex_i, text in enumerate(batch[field]):
        mt_sentences = text.split("\n") 

        for sent_i, s in enumerate(mt_sentences):
            
            # Determine if this is a formatting row
            is_formatting = (s.strip() == "") or (not any(c.isalpha() for c in s))
            
            # Add sentence-specific fields
            out["sentence_idx"].append(sent_i)
            out["src_sentence"].append(batch["sentences"][ex_i][sent_i])
            out["mt_sentence"].append("" if is_formatting else s)
            out["formatting"].append(s if is_formatting else "")
            out["formatting_idxs"].append(sent_i if is_formatting else -1)
    
            out["id"].append(batch["id"][ex_i])      
    
    return out

    
# Filter out examples where sentence counts don't match BEFORE expanding
def check_sentence_match(ex, field):
    mt_sentences = ex[field].split("\n")
    return len(mt_sentences) == len(ex["sentences"])

def save_improved_translations(formatting_data, data, prompts, outputs, sample_ids, outfile):
    with open(outfile, 'w') as out_f:
        for i in range(len(outputs)):
            entry = {
                "sample_id": sample_ids[i],
                "sentence_idx": data[i]["sentence_idx"],
                "original_sentence": data[i]["src_sentence"],
                "mt_sentence": data[i]["mt_sentence"],
                "improved_mt_prompt": prompts[i],
                "improved_mt_output": outputs[i].outputs[0].text,
            }
            out_f.write(json.dumps(entry) + "\n")
            
        for j in range(len(formatting_data)):
            entry = {
                "sample_id": formatting_data[j]["id"],
                "sentence_idx": formatting_data[j]["sentence_idx"],
                "formatting": formatting_data[j]["formatting"],
            }
            out_f.write(json.dumps(entry) + "\n")
            
def main(input_path: str, exclude: list[str] | None, model: str, output_dir: str, temperature: float,
         top_p: float, top_k: int, max_tokens: int, min_p: float,
         language: str, filter_reasoning: bool,
         filter_for_correct: bool, lids: list[str] | None, task: str, generator: str | None,
         src_field: str | None, debug: bool, presence_penalty: float | None, repetition_penalty: float | None,
         gpu_memory_utilization: float | None = None, max_model_len: int | None = None,
         enforce_eager: bool | None = None, tensor_parallel_size: int | None = None,
         disable_custom_all_reduce: bool | None = None,
         num_shards: int = 1, shard_index: int = 0):

    data = list()
    print("Warning: Setting null scores to False")
    with open(input_path, 'r') as f:
        for line in f:
            ex = json.loads(line)
            
            # First pass: replace all NaN with None across all fields
            for key, val in ex.items():
                if isinstance(val, float) and math.isnan(val):
                    ex[key] = None
                    
            # Normalize all fields: 
            if ("prompt" in ex) and (not isinstance(ex["prompt"], str)):
                ex["prompt"] = str(ex["prompt"])
            if ("thinking" in ex) and (not isinstance(ex["thinking"], str)):
                ex["thinking"] = str(ex["thinking"])
            if ("input" in ex) and (not isinstance(ex["input"], str)):
                ex["input"] = str(ex["input"])
            if ("answer" in ex) and (not isinstance(ex["answer"], str)):
                ex["answer"] = str(ex["answer"])
            if ("content" in ex) and (not isinstance(ex["content"], str)):
                ex["content"] = str(ex["content"])
            if ("dataset" in ex) and (not isinstance(ex["dataset"], str)):
                ex["dataset"] = str(ex["dataset"])
            if ("src_lang" in ex) and (not isinstance(ex["src_lang"], str)):
                ex["src_lang"] = str(ex["src_lang"])
            if ("tgt_lang" in ex) and (not isinstance(ex["tgt_lang"], str)):
                ex["tgt_lang"] = str(ex["tgt_lang"])
            if ("tgt" in ex) and (not isinstance(ex["tgt"], str)):
                ex["tgt"] = str(ex["tgt"])
            if ("language" in ex) and (not isinstance(ex["language"], str)):
                ex["language"] = str(ex["language"])
            if ("id" in ex) and (not isinstance(ex["id"], str)):
                ex["id"] = str(ex["id"])
            if ("reference" in ex) and (not isinstance(ex["reference"], str)):
                ex["reference"] = str(ex["reference"])
                    
            # Normalize "score" to bool or None
            val = ex.get("score", None)
            
            if isinstance(val, float) and math.isnan(val):
                ex["score"] = False
                
            elif isinstance(val, str):
                s = val.strip().lower()
                
                if s in ("true"):
                    ex["score"] = True
                elif s in ("false"):
                    ex["score"] = False
                else:
                    print(f"Unrecognized score string: {val}, setting to False")
                    ex["score"] = False
                    
            elif val is None:
                ex["score"] = False
                
            # if already bool, keep as-is
            data.append(ex)
    
    data = Dataset.from_list(data)
    
    if debug:
        data = data.select(i for i in list(range(0, min(10, len(data)))) if i < len(data))

    if ("thinking" not in data.column_names) and ("content" in data.column_names):
        print("Parsing thinking and answer from content field")
        data = data.map(parse_content, fn_kwargs={"model": generator},)
    
    print("Loaded {} examples".format(len(data)))
    
    if exclude is not None:
        print("Filter out examples from excluded datasets:", exclude)
        
        data = filter_ids(data, exclude)
    
    if filter_for_correct:
        print("Filtering dataset for correct answers")
        
        data = filter_correct(data)
    
    if filter_reasoning:
        print("Filtering dataset for reasoning problems")
        
        data = Dataset.from_list(data)
        
        data = data.map(add_subject)
        
        metadata = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
        
        data = data.map(lambda example: add_question_data(example, metadata))
        
        data = data.filter(prompt_global_mmlu.filter_reasoning)
        
        print("Filtered to {} reasoning samples".format(len(data)))
    
    llm = prompt_global_mmlu.load_model(model,
                                        gpu_memory_utilization=gpu_memory_utilization,
                                        max_model_len=max_model_len,
                                        enforce_eager=enforce_eager,
                                        tensor_parallel_size=tensor_parallel_size,
                                        disable_custom_all_reduce=disable_custom_all_reduce)
    tokenizer = AutoTokenizer.from_pretrained(model)
    formatting_data = None
    if task == "lid":
        data = Dataset.from_list(data)
        data = data.map(get_sentences, batched=True, remove_columns=data.column_names, fn_kwargs={"field": "thinking"})
        data = data.filter(lambda example: example["sentence"].strip() != "")
        data = data.map(get_languages)
    elif task == "improve_mt":
        language = CODE2LANGUAGE[language]
        
        if src_field is None:
            raise ValueError("For improve_mt task, --src_field must be specified") 
        
        data = Dataset.from_list(data)
        
        original_len = len(data)
        data = data.filter(check_sentence_match, fn_kwargs={"field": src_field})
        print(f"Filtered out {original_len - len(data)} examples with mismatched sentence counts")
        
        print("Processing MT sentences...")

        data = data.map(
            get_mt_sentences, 
            batched=True, 
            remove_columns=data.column_names,
            fn_kwargs={"field": src_field}
        )
        print("Data mapped to {} sentence-level instances".format(len(data)))
        # Drop formatting-only rows
        non_formatting_data = data.filter(lambda example: example["mt_sentence"].strip() != "")
        print("{} instances remain after filtering out formatting-only rows".format(len(non_formatting_data)))
        
        formatting_data = data.filter(
                                lambda example: example["mt_sentence"].strip() == ""
                            )
        # Build improved_mt_prompt
        data = non_formatting_data.map(get_improved_mt, fn_kwargs={"language": language})
        print("{} instances with prompt constructed".format(len(data)))
    elif task == "improve_mt_rr":
        language = CODE2LANGUAGE[language]
        
        if src_field is None:
            raise ValueError("For improve_mt_rr task, --src_field must be specified") 
        
        data = Dataset.from_list(data)
        
        original_len = len(data)
        data = data.filter(check_sentence_match, fn_kwargs={"field": src_field})
        print(f"Filtered out {original_len - len(data)} examples with mismatched sentence counts")
        
        print("Processing MT sentences...")

        data = data.map(
            get_mt_sentences, 
            batched=True, 
            remove_columns=data.column_names,
            fn_kwargs={"field": src_field}
        )
        
        print("Data mapped to {} sentence-level instances".format(len(data)))
        
        # Drop formatting-only rows
        non_formatting_data = data.filter(lambda example: example["mt_sentence"].strip() != "")
        
        print("{} instances remain after filtering out formatting-only rows".format(len(non_formatting_data)))
        
        formatting_data = data.filter(
                                lambda example: example["mt_sentence"].strip() == ""
                            )
        
        # Build improved_mt_prompt
        data = non_formatting_data.map(get_improved_mt_refine_random, fn_kwargs={"language": language})
        
        print("{} instances with prompt constructed".format(len(data)))
    elif task == "accuracy":
        data = data.map(score_accuracy)
    elif task == "fluency":
        data = data.map(score_fluency)
    elif task == "translation":
        data = data.map(score_translation)
    elif task == "lexical_retention":
        data = data.map(score_lexical_retention)
    elif task == "word_lid":
        if lids is None or len(lids) != 2:
            raise ValueError("For word_lid task, exactly two language IDs must be provided via --lids")
        data = data.map(get_word_lid,
                        fn_kwargs={"lang1": lids[0], 
                                   "lang2": lids[1]})
    else:
        raise ValueError(f"Unrecognized task: {task}")
    
    input_list = []
    sample_ids = []
    file_prefixes = []
    sources = []
    
    for ex in tqdm.tqdm(data):
        prompt_name = ""
        
        if task == "lid":
            prompt_name = "lid_prompt"
        elif task == "accuracy":
            prompt_name = "accuracy_prompt"
        elif task == "fluency":
            prompt_name = "fluency_prompt"
        elif task == "translation":
            prompt_name = "translation_prompt"
        elif task == "lexical_retention":
            prompt_name = "lexical_retention_prompt"
        elif task == "word_lid":
            prompt_name = "word_lid_prompt"
        elif task == "improve_mt":
            prompt_name = "improved_mt_prompt"
        elif task == "improve_mt_rr":
            prompt_name = "improved_mt_prompt"
            
        if ex[prompt_name] == "":
            continue
        
        input_list.append(ex[prompt_name])
        sample_ids.append(ex["id"])
        
        if "source_file" in ex:
            sources.append(ex["source_file"])
        else:
            sources.append(input_path)

        file_prefix = os.path.join(output_dir, os.path.dirname(ex['id']))

        if not os.path.exists(file_prefix):
            os.makedirs(file_prefix)

        file_prefixes.append(file_prefix)

    if num_shards > 1:
        print(f"Sharding {len(input_list)} examples: processing shard {shard_index} of {num_shards}")
        input_list = shard_items(input_list, num_shards, shard_index)
        sample_ids = shard_items(sample_ids, num_shards, shard_index)
        sources = shard_items(sources, num_shards, shard_index)
        file_prefixes = shard_items(file_prefixes, num_shards, shard_index)
        print(f"This shard has {len(input_list)} examples")

    print("Generating responses")
    
    prompts, outputs = [], []
    
    if model == "google/gemma-3-27b-it":
        prompts, outputs = get_response_gemma(model=llm, tokenizer=tokenizer, inputs=input_list, temp=temperature, top_p=top_p, max_toks=max_tokens, top_k=top_k,
                                             min_p=min_p, model_str=model, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty)
    else:
        prompts, outputs = get_response_qwen3(model=llm, tokenizer=tokenizer, inputs=input_list, temp=temperature, top_p=top_p, max_toks=max_tokens, top_k=top_k,
                                            min_p=min_p, model_str=model, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty)

    if debug:
        # print prompts and outputs
        for i in range(len(prompts)):
            print(f"Prompt {i}: {prompts[i]}")
            print(f"Output {i}: {outputs[i].outputs[0].text}")
            print("------")

    # save outputs, including prompts
    if task == "lid":
        with open(os.path.join(output_dir, lid_output_filename(num_shards, shard_index)), 'w') as out_f:
            for i in range(len(outputs)):
                entry = {
                    "sample_id": sample_ids[i],
                    "lid_prompt": prompts[i],
                    "lid_output": outputs[i].outputs[0].text,
                    "source_file": sources[i]
                }
                out_f.write(json.dumps(entry) + "\n")
    elif task == "improve_mt":
        save_improved_translations(formatting_data, data, prompts, outputs, sample_ids, os.path.join(output_dir, "improved-mt-outputs.jsonl"))
    elif task == "improve_mt_rr":
        save_improved_translations(formatting_data, data, prompts, outputs, sample_ids, os.path.join(output_dir, "improved-mt-rr-outputs.jsonl"))
    elif task == "accuracy":
        with open(os.path.join(output_dir, "accuracy-outputs.jsonl"), 'w') as out_f:
            for i in range(len(outputs)):
                entry = {
                    "sample_id": sample_ids[i],
                    "acc_prompt": prompts[i],
                    "acc_output": outputs[i].outputs[0].text,
                    "source_file": sources[i]
                }
                out_f.write(json.dumps(entry) + "\n")
    elif task == "fluency":
        with open(os.path.join(output_dir, "fluency-outputs.jsonl"), 'w') as out_f:
            for i in range(len(outputs)):
                entry = {
                    "sample_id": sample_ids[i],
                    "fluency_prompt": prompts[i],
                    "fluency_output": outputs[i].outputs[0].text,
                    "source_file": sources[i]
                }
                out_f.write(json.dumps(entry) + "\n")
    else:
        prompt_global_mmlu.save_outputs(prompts, outputs, sample_ids, file_prefixes)
    
def build_parser():
    parser = argparse.ArgumentParser(
        description="Identify languages in reasoning text using a language identification model.",
        usage="python lid.py <input_file> --model <model_name> --generator <generator_name> --output_dir <output_dir> --language <lang> --task <task> --max_tokens <int> --temperature <float> --top_p <float> --top_k <int> --min_p <float> [--exclude <dataset_paths>] [--filter_reasoning] [--filter_correct] [--lids <language_codes>]"
    )
    parser.add_argument("input", type=str, help="Path to input data to annotate")
    parser.add_argument("--exclude", type=str, nargs='+', help="Path to datasets to exclude")
    parser.add_argument("--max_tokens", type=int, required=False, help="Maximum number of output tokens per example")
    parser.add_argument("--model", type=str, required=True, help="Model name for annotation")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory to save prompts and responses")
    parser.add_argument("--temperature", type=float, required=True, help="Temperature for sampling")
    parser.add_argument("--top_p", type=float, required=True, help="Top-p for sampling")
    parser.add_argument("--top_k", type=int, required=False, help="Top-k for sampling")
    parser.add_argument("--min_p", type=float, required=False, help="Minimum probability threshold for filtering")
    parser.add_argument("--language", type=str, required=False, help="Language code/name for the input data")
    parser.add_argument("--filter_reasoning", action='store_true', help="Whether to filter for reasoning problems only")
    parser.add_argument("--filter_correct", action='store_true', help="Whether to filter for correct answers only")
    parser.add_argument("--lids", nargs="+", help="List of language IDs to consider for word LID")
    parser.add_argument("--generator", type=str, required=False, help="Generator model name")
    parser.add_argument("--task", type=str, help="Annotation task. One of: lid, accuracy, fluency, translation, lexical_retention", required=True)
    parser.add_argument("--src_field", type=str, required=False, help="Source field in the input data to use for translation refinement")
    parser.add_argument("--debug", action='store_true', help="Whether to run in debug mode with only the first 10 examples")
    parser.add_argument("--presence_penalty", type=float, required=False, help="Presence penalty for sampling")
    parser.add_argument("--repetition_penalty", type=float, required=False, help="Repetition penalty for sampling")
    parser.add_argument("--gpu_memory_utilization", type=float, required=False, help="Fraction of each GPU's memory vLLM may use. Omit to keep vLLM's default (0.9). Raise toward e.g. 0.95 to claw back KV cache headroom on smaller GPUs.")
    parser.add_argument("--max_model_len", type=int, required=False, help="vLLM context window (prompt + generated tokens). Omit to use the model's configured max_position_embeddings. Lower it (well above the longest expected prompt+output) to fit the KV cache in less GPU memory.")
    parser.add_argument("--enforce_eager", action='store_true', default=None, help="Skip vLLM's CUDA graph capture to free additional GPU memory, at some decode speed cost. Omit to keep vLLM's default (graphs on).")
    parser.add_argument("--tensor_parallel_size", type=int, required=False, help="vLLM tensor parallel degree. Omit to use the number of GPUs in CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--disable_custom_all_reduce", action='store_true', default=None, help="Disable vLLM's custom all-reduce kernel for tensor-parallel jobs. Needed on cross-socket GPU pairs (SYS-linked in `nvidia-smi topo -m`), where it hangs the first forward pass after CUDA graph capture instead of erroring. Omit to keep vLLM's default (on).")
    parser.add_argument("--num_shards", type=int, default=1, help="Split the input into this many contiguous shards and process only --shard_index's. Default 1 (no sharding).")
    parser.add_argument("--shard_index", type=int, default=0, help="Which shard (0-indexed, < --num_shards) this run should process. Default 0.")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    main(input_path=args.input, exclude=args.exclude, model=args.model, output_dir=args.output_dir, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
         max_tokens=args.max_tokens, min_p=args.min_p, language=args.language, filter_reasoning=args.filter_reasoning,
         filter_for_correct=args.filter_correct, lids=args.lids, generator=args.generator,
         task=args.task, src_field=args.src_field, debug=args.debug, presence_penalty=args.presence_penalty, repetition_penalty=args.repetition_penalty,
         gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
         enforce_eager=args.enforce_eager, tensor_parallel_size=args.tensor_parallel_size,
         disable_custom_all_reduce=args.disable_custom_all_reduce,
         num_shards=args.num_shards, shard_index=args.shard_index)