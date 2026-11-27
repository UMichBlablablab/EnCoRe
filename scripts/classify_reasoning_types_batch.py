# classify_reasoning_types_batch.py
# Modified from the original by Ray Tam @ Appier Research: https://github.com/appier-research/language-matters/blob/main/classify_reasoning_types_batch.py
"""
Usage:
python classify_reasoning_types_batch.py \
    --model_name gemini-2.5-flash \
    --reasoning_kind_def_json path/to/reasoning_kind_def.json \
    --input_jsonl path/to/input.jsonl \
    --local_input_dir ./inputs \
    --gcs_download_path gs://your-bucket/outputs \
    --gcs_upload_path gs://your-bucket/inputs \
    --local_download_path ./predictions \
    --task bloom
"""
#

"""
--input_jsonl should have these fields:
"model": model,
"dataset": dataset,
"language": language,
"input": prompt,
"formatted_steps": formatted_steps,
"id": question id
"""
from google import genai
import time
import json
from dotenv import load_dotenv
from pathlib import Path
from argparse import ArgumentParser, Namespace

from count_reasoning_types_batch import upload_to_gcs, create_batch_job, download_from_gcs

import os
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "YOUR_GOOGLE_APPLICATION_CREDENTIALS_JSON_PATH"  # Set your Google Cloud credentials JSON path

import re
import sys

def setup_args() -> Namespace:
    if os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == "YOUR_GOOGLE_APPLICATION_CREDENTIALS_JSON_PATH":
        print("Warning: Please set your Google Cloud credentials JSON path in the script.")
        print("Attempting to read credentials from google.json . . .")

        try:
            with open("google.json", "r") as f:
                creds = json.load(f)
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "google_temp.json"
            with open("google_temp.json", "w") as f:
                json.dump(creds, f)
            print("Credentials loaded from google.json and saved to google_temp.json")
        except Exception as e:
            print(f"Failed to load credentials from google.json: {e}")
            sys.exit(1)

    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, default="gemini-2.5-flash")
    parser.add_argument("--reasoning_kind_def_json", type=str, required=False, help="The JSON file containing the reasoning kind definitions")
    parser.add_argument("--input_jsonl", type=str, required=True, help="The jsonl file containing the segmented reasoning steps of the LLM")
    parser.add_argument("--local_input_dir", type=str, required=True, help="Local directory to save preprocessed input jsonl file, e.g., ./inputs")
    parser.add_argument("--gcs_download_path", type=str, required=True, help="The GCS path to download the predictions from, e.g., gs://multilingual-cot/outputs")
    parser.add_argument("--gcs_upload_path", type=str, required=True, help="The GCS path to upload the input jsonl to, e.g., gs://multilingual-cot/inputs")
    parser.add_argument("--local_download_path", type=str, required=True, help="The local path to save the downloaded predictions.jsonl file, e.g., ./predictions")
    parser.add_argument("--task", type=str, required=True, help="The annotation task to perform, out of ['csw', 'bloom', 'csw_contrast', 'language_roles', 'lexical_ambiguity_resolution', 'parenthetical_translation', 'lexical_retention', 'quotes', 'technical_terms', 'answer_language', 'math', 'code', 'fluency', 'scope', 'segment_by_language', 's1k_grade', 'consistency']")
    return parser.parse_args()

def extract_path_components(input_jsonl: Path):
    return str(input_jsonl).split('/')

def get_file_save_name(input_jsonl: str) -> str:
    """Create a save filename from the input path components."""
    return input_jsonl.replace("/", "_") + "_predictions.jsonl"

def get_gcs_upload_path(input_jsonl: Path, gcs_upload_prefix: str) -> str:
    """Generate the GCS upload path for the input file."""
    suffix = extract_path_components(input_jsonl)[-1]
    return f"{gcs_upload_prefix}/{suffix}"

def get_gcs_download_dir(input_jsonl: Path, gcs_download_prefix: str) -> str:
    """Generate the GCS download directory for the input file."""
    suffix = extract_path_components(input_jsonl)[-1].replace(".jsonl", "_predictions.json")
    return f"{gcs_download_prefix}/{suffix}"

def strip_all_lines(text: str) -> str:
    return "\n".join([line.strip() for line in text.split("\n")])

def get_rtype2def_str(rtype2def: dict[str, str]) -> str:
    return "\n".join([f"{idx + 1}. {name}: {definition}" for idx, (name, definition) in enumerate(rtype2def.items())])

def get_language_role_mapping(problem: str,
                              reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    You are tasked with identifying the languages used for different roles in the reasoning process. 
    
    The roles are defined as follows, in the format "<role>: <role_definition>"
    ```
    {{
        "Language of Core Reasoning": "The primary language used for the logical progression and problem-solving steps of the reasoning process.",
        "Language of Internal Monologue": "The language in which the model uses conversational phrases and self-correction markers common in human thought processes, such as \"Okay, so...\", \"Let's see.\", \"Wait,\", \"Hmm.\", \"No.\", \"Alright,\" to structure its reasoning and signal its thought progression.",
        "Language of Problem Deconstruction": "The language used when breaking down or rephrasing parts of the original problem statement or options.",
        "Language of Self-Correction": "The language used by the model during self-correction or re-evaluation of its understanding.",
        "Language of External Knowledge Retrieval": "The language used when recalling or integrating external information or general knowledge relevant to the problem."
    }}
    ```

    The languages are defined as follows, in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    Identify the primary language used for each role in the reasoning process, outputting your answer using the above two-letter ISO 639 language codes.
    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify a language for a role, please return "None" for that role.
    
    Return your answer in the following JSON format:
    ```
    {{
        "core_reasoning_language": "<language_code | None>",
        "internal_monologue_language": "<language_code | None>",
        "problem_deconstruction_language": "<language_code | None>",
        "self_correction_language": "<language_code | None>",
        "external_knowledge_retrieval_language": "<language_code | None>"
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_lexical_ambiguity_resolution(problem: str,
                                     reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, you are tasked with determining whether the model performs Lexical Ambiguity Resolution.

    Lexical Ambiguity Resolution occurs when the model identifies terms that are unclear or ambiguous in one language and attempts to clarify their meaning in another language.
    
    For each step in which Lexical Ambiguity Resolution occurs, you should also determine which language the unclear/ambiguous terms are originally in ("ambiguous_language"), and which language is used for the Lexical Ambiguity Resolution ("resolution_language").
    
    The languages are defined as follows, in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify a language for a role, please return "None" for that role.
    
    Return your answer in the following JSON format:
    ```
    {{
        [<step_idx>: {{"ambiguous_language": "<language_code | None>",
                      "resolution_language": "<language_code | None>"}},
        <step_idx>: {{"ambiguous_language": "<language_code | None>",
                      "resolution_language": "<language_code | None>"}},
                      ...]
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_parenthetical_translation(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, you are tasked with identifying any cases of Parenthetical Translation.

    Parenthetical Translation occurs when the model provides a direct translation of a single word or short phrase in parentheses, often immediately after the term appears, reinforcing the precise meaning of a concept for clarity and accuracy. 
    
    For each step in which Parenthetical Translation occurs, you should extract the original term ("<original_term>"), its parenthetical translation ("<parenthetical_translation>"), the source language of the original term ("<source_language>"), and the target language of the parenthetical translation ("<target_language>").
    
    Use the following language codes, provided in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify a language for a role, please return "None" for that role.
    
    Return your answer in the following JSON format:
    ```
    {{
        [<step_idx>: [{{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                      {{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                        ...],
        <step_idx>: [{{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                      {{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                        ...],
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_lexical_retention(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, you are tasked with identifying any cases of Lexical Retention.

    Lexical Retention occurs when the model retains specific words or phrases from the original language of the problem within its reasoning, without translating them to the primary language of reasoning.
    
    For each step in which Lexical Retention occurs, you should extract any retained terms ("<retained_term>") and the translation of each retained term to English ("<english_translation>").

    Return your answer in the following JSON format:
    ```
    {{
        [<step_idx>: [{{"retained_term": "<retained_term>",
                        "english_translation": "<english_translation>"}},
                      {{"retained_term": "<retained_term>",
                        "english_translation": "<english_translation>"}},
                        ...],
        <step_idx>: [{{"retained_term": "<retained_term>",
                        "english_translation": "<english_translation>"}},
                      {{"retained_term": "<retained_term>",
                        "english_translation": "<english_translation>"}},
                        ...],
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_direct_quotes(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, you are tasked with identifying any cases of Direct Quotation.

    Direct Quotation occurs when the model repeats parts of the original problem statement in its reasoning word-for-word.

    The quotes can be in the original language of the problem or in another language, and they may be enclosed in quotation marks or not.
    
    For each step in which Direct Quotation occurs, you should extract each quoted span of text ("<quotation_text>") and the language of the quoted text ("<quotation_language>").

    Use the following language codes, provided in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify the language, please return "None."
    
    Return your answer in the following JSON format:
    ```
    {{
        [<step_idx>: [{{"quotation_text": "<quotation_text>",
                        "quotation_language": "<language_code | None>"}},
                      {{"quotation_text": "<quotation_text>",
                        "quotation_language": "<language_code | None>"}},
                        ...],
        <step_idx>: [{{"quotation_text": "<quotation_text>",
                        "quotation_language": "<language_code | None>"}},
                      {{"quotation_text": "<quotation_text>",
                        "quotation_language": "<language_code | None>"}},
                        ...],
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_technical_terms(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, identify any terms used by the model that are specialized or specific to the problem domain ("term"). 
    
    For each identified term, identify the language of the term ("language").

    Use the following language codes, provided in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify the language, please return "None."
    
    Return your answer in the following JSON format:
    ```
    {{
        [<step_idx>: [{{"term": "<term>",
                        "language": "<language_code | None>"}},
                      {{"term": "<term>",
                        "language": "<language_code | None>"}},
                        ...],
        <step_idx>: [{{"term": "<term>",
                        "language": "<language_code | None>"}},
                      {{"term": "<term>",
                        "language": "<language_code | None>"}},
                        ...],
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_answer_language(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, first determine if the model provides a final answer to the problem. Keep in mind that the model may reach a final answer at multiple points in the reasoning process and may even change its answer throughout.
    
    Second, each time the model provides a final answer, identify the language used to state the final answer.

    Use the following language codes, provided in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify the language, please return "None."
    
    Return your answer in the following JSON format:
    ```
    {{<step_idx>: "<language_code | None>",
      <step_idx>: "<language_code | None>",
       ...
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_math(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, determine if the model integrates mathematical symbols, equations, or expressions directly within natural language sentences or phrases.

    If the model does integrate math with natural language, answer "True" for that step. Otherwise, answer "False".
    
    Return your answer in the following JSON format:
    ```
    {{<step_idx>: <True | False>,
      <step_idx>: <True | False>,
       ...
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_code(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    For each step, determine if the model integrates code with natural language.
    
    This could look like embedding code snippets, programming language constructs, or pseudocode directly within natural language sentences or phrases.

    If the model does integrate code with natural language, answer "True" for that step. Otherwise, answer "False".
    
    Return your answer in the following JSON format:
    ```
    {{<step_idx>: <True | False>,
      <step_idx>: <True | False>,
       ...
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_scope(problem: str, reasoning: str) -> str:
    prompt = f"""
    Here is the reasoning process that a model generated when it tried to solve a problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    Determine if the model performs any of the following types of code-switching in its reasoning process and respond with either "True" or "False" for each type:
    - word_level: The model inserts individual words from one language/script into a sentence primarily in another language/script.
    - phrase_level: Phrases within a single sentence are in different languages/scripts.
    - sentence_level: Within a given reasoning step, entire sentences are in different languages/scripts, but the sentences are not mixed within the same sentence.
    - step_level: Out of all reasoning steps, there are at least two reasoning steps where the model uses different languages/scripts, but the steps themselves are not mixed within the same step.
    - instance_level: The model uses only a single language/script throughout the entire reasoning process, but this language/script is different from the language/script of the problem statement.
    
    Return your answer in the following JSON format:
    ```
    {{"word_level": <True | False>,
      "phrase_level": <True | False>,
      "sentence_level": <True | False>,
      "step_level": <True | False>,
      "instance_level": <True | False>
    }}
    ```
    """.strip()

    return strip_all_lines(prompt)

def get_fluency(reasoning: str) -> str:
    prompt = f"""
    Here is the reasoning process that a model generated when it tried to solve a problem.
        
    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    First, determine if the reasoning contains any code-switching, defined as the use of multiple scripts or languages within the reasoning process.
    Then, rate the overall fluency of the code-switching in the reasoning process on a scale from 1 to 5, where fluency describes the accuracy and naturalness of the code-switching.
    The scale is defined as follows, in the format <index>. <description>:
    
    0. No code-switching
    1. Very disfluent
    2. Somewhat disfluent
    3. Neither fluent nor disfluent
    4. Somewhat fluent
    5. Very fluent

    Return your answer as "<index>".
    """.strip()

    return strip_all_lines(prompt)

def get_csw_brainstorming_prompt_contrast(
    problem: str,
    reasoning: str,
):
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    You are tasked with analyzing any code-switching strategies used in the above reasoning, where code-switching is defined as the use of multiple scripts or languages. Your goal is to extract and describe patterns based on various criteria that characterize how the model uses code-switching in its reasoning.
    
    Please follow these guidelines:

    1. Identify multiple *meaningful criteria* that differentiate code-switching strategies. Each criterion should have a clear and descriptive name that reflects a real aspect of the code-switching process. **Do not use generic placeholders like ‘Criterion 1’.**
    
    2. For each criterion, describe two contrasting *pattern types* (e.g., *Intersentential* vs. *Intrasentential*, or *Quotation* vs. *Translation*).

    3. Present your analysis in the following format, using <patterns> and </patterns> tags to enclose the list:
    
    <patterns>
    Descriptive Criterion Name (Pattern A vs. Pattern B)
    Descriptive Criterion Name (Pattern A vs. Pattern B)
    ...
    Descriptive Criterion Name (Pattern A vs. Pattern B)
    </patterns>

    4. Do not include any explanations or commentary within the <patterns> tags.

    5. The example format above is only a guide. You are encouraged to define your own diverse and insightful pattern criteria based on the given model reasoning.

    6. If no code-switching is observed in the reasoning, simply return "<patterns></patterns>".
    """.strip()

    return strip_all_lines(prompt)

def get_csw_brainstorming_prompt(
    problem: str,
    reasoning: str,
):
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    You are tasked with analyzing any code-switching strategies used in the above reasoning, where code-switching is defined as the use of multiple scripts or languages. Your goal is to extract and describe patterns based on various criteria that characterize how the model uses code-switching in its reasoning.
    
    Please follow these guidelines:

    1. Identify multiple *meaningful criteria* that differentiate code-switching strategies. Each criterion should have a clear and descriptive name that reflects a real aspect of the code-switching process. **Do not use generic placeholders like ‘Criterion 1’.**
    
    2. For each criterion, provide a brief description.

    3. Present your analysis in the following format, using <patterns> and </patterns> tags to enclose the list:
    
    <patterns>
    Descriptive Criterion Name (Description of the Criterion)
    Descriptive Criterion Name (Description of the Criterion)
    ...
    Descriptive Criterion Name (Description of the Criterion)
    </patterns>

    4. Do not include any additional explanations or commentary within the <patterns> tags.

    5. If no code-switching is observed in the reasoning, simply return "<patterns></patterns>".
    """.strip()

    return strip_all_lines(prompt)

def get_bloom_classification_prompt(
    problem: str,
    reasoning: str,
    rtype2def_str: str
) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that an LLM generated when it tried to solve the problem.

    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    Your task is to classify each reasoning step into one of the following reasoning types: (specified by <type_index>. <type_name>: <definition>)
    {rtype2def_str}

    Generate the rationale before you make the classification.
    Provide your output in the following format:

    [Reasoning]
    <step_1><rationale_1><type_name_1></step_1>
    <step_2><rationale_2><type_name_2></step_2>
    ...

    [Final answer]
    <step_1><type_name_1></step_1>
    <step_2><type_name_2></step_2>
    ...
    """.strip()
    return strip_all_lines(prompt)

def get_consistency(problem: str,
                    reasoning: str,
                    terms: str) -> str:
    prompt = f"""
    Here is a problem and the reasoning process that a model generated when it tried to solve the problem.
        
    Problem: (enclosed in double backticks)
    ``
    {problem}
    ``

    Reasoning process: (enclosed in triple backticks, the reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>)
    ```
    {reasoning}
    ```

    Here are some terms used by the model in its reasoning that are specialized or specific to the problem domain:
    ```
    {terms}
    ```

    Rate the overall language consistency of the terms above on a scale of 1 to 5, where consistency describes whether the terms above, once introduced in one language, are consistently maintained in that language or switch back and forth between languages throughout the model's reasoning.
    The scale is defined as follows, in the format <index>. <description>:
    0. No terms used
    1. Very inconsistent
    2. Somewhat inconsistent
    3. Neither consistent nor inconsistent
    4. Somewhat consistent
    5. Very consistent

    Return your answer as "<index>". Do not provide any additional explanations or commentary.
    """.strip()

    return strip_all_lines(prompt)

def segment_by_language(reasoning: str) -> str:
    prompt = f"""
    The following are reasoning processes that a model generated when it tried to solve a problem.
    Each reasoning process has been split into distinct reasoning steps in the format of <step_idx><reasoning_step_content></step_idx>.
    
    Split each reasoning step into segments according to the following criteria:
    1. Each segment should consist of the largest possible contiguous span of text written in the same language and script.
    2. The segments should be ordered by their appearance in the reasoning step.

    Additionally, for each segment, you should also identify the language of the segment.
 
    Use the following language codes, provided in the format "<language_name>: <language_code>":
    ```
    {{
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "German": "de",
        "English": "en",
        "Spanish": "es",
        "Farsi": "fa",
        "French": "fr",
        "Greek": "el",
        "Hausa": "ha",
        "Hindi": "hi",
        "Indonesian": "id",
        "Italian": "it",
        "Japanese": "ja",
        "Korean": "ko",
        "Burmese": "my",
        "Portuguese": "pt",
        "Russian": "ru",
        "Swahili": "sw",
        "Thai": "th",
        "Yoruba": "yo",
        "Chinese": "zh",
    }}
    ```

    If you identify a language not listed above, please use the appropriate two-letter ISO 639 language code for that language.
    If you are unable to identify the language, please return "None."

    Return your segmentation output in the following format:
    ```
    {{
        <step_idx>: [{{"segment": "<segment_text>",
                      "language": "<language_code | None>"}},
                      {{"segment": "<segment_text>",
                      "language": "<language_code | None>"}},
                      ...],
        <step_idx>: [{{"segment": "<segment_text>",
                      "language": "<language_code | None>"}},
                      {{"segment": "<segment_text>",
                      "language": "<language_code | None>"}},
                      ...],
        ...
    }}
    ```

    Example reasoning process:
    ```
    <step_1>嗯，我现在要解决这个关于2008年全球最大公司报告企业责任比例的单选题。题目给出的选项是A到D，分别是50%、60%、70%、80%。我需要仔细思考，可能的话回忆相关的知识点或者查找相关数据。</step_1>
    <step_2>首先，这个题目涉及的是企业社会责任（CSR）报告的历史数据。2008年应该是一个比较关键的年份，因为那时候企业社会责任逐渐受到重视，可能一些大公司开始更多地公开他们的责任报告。但具体的数据可能不太容易准确记得，尤其如果之前没有专门学过这方面的知识的话，可能需要一些推断。</step_2>
    ```

    Example segmentation output:
    ```
    {{
        <step_1>: [{{"segment": "嗯，我现在要解决这个关于2008年全球最大公司报告企业责任比例的单选题。题目给出的选项是",
                     "language": "zh"}},
                   {{"segment": "A",
                     "language": "en"}},
                   {{"segment": "到",
                     "language": "zh"}}, 
                   {{"segment": "D",
                     "language": "en"}},
                   {{"segment": "，分别是50%、60%、70%、80%。我需要仔细思考，可能的话回忆相关的知识点或者查找相关数据。",
                     "language": "zh"}}],
        <step_2>: [{{"segment": "首先，这个题目涉及的是企业社会责任（",
                     "language": "zh"}},
                   {{"segment": "CSR",
                     "language": "en"}},
                   {{"segment": "）报告的历史数据。2008年应该是一个比较关键的年份，因为那时候企业社会责任逐渐受到重视，可能一些大公司开始更多地公开他们的责任报告。但具体的数据可能不太容易准确记得，尤其如果之前没有专门学过这方面的知识的话，可能需要一些推断。"}}]
    }}

    Reasoning process:
    ```
    {reasoning}
    ```

    Segmentation output:
    """.strip()

    return strip_all_lines(prompt)

def format_reasoning_steps(reasoning_steps: list) -> str:
    """Curate the steps in the format of <step_idx><reasoning_step_content></step_idx>"""
    return '\n'.join([f"<step_{idx}>{step}</step_{idx}>" for idx, step in enumerate(reasoning_steps, start=1)])

def parse_terms(response: dict) -> str:
    candidates = response.get("candidates", [])
    content = {}
    if candidates and "content" in candidates[0]:
        parts = candidates[0]["content"].get("parts", [])
        if parts:
            content_str = ""
            try:
                pattern = r"```json\s*([\s\S]*?)\s*```"
                match = re.search(pattern, parts[0]["text"])
                if match:
                    content_str = match.group(1).strip()
                else:
                    content_str = parts[0]["text"].strip()
                content_str = re.sub(
                    r'(?m)(^|[,{]\s*)([a-zA-Z0-9_]+)(\s*):',
                    lambda m: f'{m.group(1)}"{m.group(2)}"{m.group(3)}:' if not m.group(2).startswith('"') else m.group(0),
                    content_str
                )
                try:
                    content = json.loads(content_str)
                    if not isinstance(content, dict):
                        content = {}
                except json.JSONDecodeError:
                    content = {}
            except Exception:
                content = {}
    
    terms = []
    for step in content:
        for term in content[step]:
            term_text = term.get("term", "")
            if term_text:
                terms.append(term_text)

    return ', '.join(terms) if terms else "No terms found"

def get_s1k_grade(problem: str,
                  attempt: str,
                  solution: str) -> str:
    prompt = f"""
    You are an AI assistant for grading a science problem. The user will provide you with the question itself, an attempt made by a student and the correct answer to the problem. Your job is to judge whether the attempt is correct by comparing it with the correct answer. If the expected solution concludes with a number or choice, there should be no ambiguity. If the expected solution involves going through the entire reasoning process, you should judge the attempt based on whether the reasoning process is correct with correct answer if helpful.
    
    The user will provide the attempt and the correct answer in the following format:

    # Problem
    {{problem}}

    ## Attempt
    {{attempt}}

    ## Correct answer
    {{solution}}

    Explain your reasoning, and end your response on a new line with only "Yes" or "No" (without quotes).

    # Problem
    {problem}

    ## Attempt
    {attempt}

    ## Correct answer
    {solution}
    """

    return strip_all_lines(prompt)
    
def create_batch_prediction_input_jsonl(
    input_jsonl: str,
    batch_prediction_jsonl_dir: str,
    task: str,
    rtype2def_str: str="",
) -> str:
    batch_prediction_jsonl_path = os.path.join(batch_prediction_jsonl_dir, get_file_save_name(input_jsonl=input_jsonl))
    with open(batch_prediction_jsonl_path, 'w') as f:
        f.write('')

    with open(input_jsonl, 'r') as f:
        for i, line in enumerate(f):
            data_row = json.loads(line)
            reasoning_steps = data_row["formatted_steps"]

            reasoning = ""
            if task != "consistency": # consistency task already has formatted steps
                reasoning = format_reasoning_steps(reasoning_steps)
            else:
                reasoning = reasoning_steps

            prompt = ""

            if task == "bloom":
                prompt = get_bloom_classification_prompt(
                    problem=data_row["prompt"],
                    reasoning=reasoning,
                    rtype2def_str=rtype2def_str
                )
            elif task == "csw":
                prompt = get_csw_brainstorming_prompt(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "csw_contrast":
                prompt = get_csw_brainstorming_prompt_contrast(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "language_roles":
                prompt = get_language_role_mapping(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "lexical_ambiguity_resolution":
                prompt = get_lexical_ambiguity_resolution(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "parenthetical_translation":
                prompt = get_parenthetical_translation(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "lexical_retention":
                prompt = get_lexical_retention(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "quotes":
                prompt = get_direct_quotes(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "technical_terms":
                prompt = get_technical_terms(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "answer_language":
                prompt = get_answer_language(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "math":
                prompt = get_math(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "code":
                prompt = get_code(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "fluency":
                prompt = get_fluency(
                    reasoning=reasoning
                )
            elif task == "scope":
                prompt = get_scope(
                    problem=data_row["prompt"],
                    reasoning=reasoning
                )
            elif task == "consistency":
                terms = parse_terms(data_row["response"])

                prompt = get_consistency(
                    problem=data_row["prompt"],
                    reasoning=reasoning,
                    terms=terms
                )
            elif task == "segment_by_language":
                prompt = segment_by_language(
                    reasoning=reasoning
                )
            elif task == "s1k_grade":
                prompt = get_s1k_grade(
                    problem=data_row["prompt"],
                    attempt=data_row["answer"],
                    solution=data_row["reference"]
                )
            else:
                raise ValueError(f"Unknown task: {task}. Supported tasks are ['csw', 'bloom', 'csw_contrast', 'language_roles', 'lexical_ambiguity_resolution', 'parenthetical_translation', 'lexical_retention', 'quotes', 'technical_terms', 'answer_language', 'math', 'code', 'fluency', 'scope', 's1k_grade', 'segment_by_language', 'consistency']")

            # https://cloud.google.com/vertex-ai/generative-ai/docs/multimodal/batch-prediction-gemini#batch_prediction_inputs_and_outputs
            # https://cloud.google.com/vertex-ai/generative-ai/docs/reference/rest/v1/GenerationConfig
            with open(batch_prediction_jsonl_path, 'a') as f:
                f.write(json.dumps({
                    "model": data_row["model"],
                    "dataset": data_row["dataset"],
                    "language": data_row["language"],
                    "input": data_row["input"],
                    "id": data_row["id"],
                    "request": {"contents": [{"parts": {"text": prompt}, "role": "user"}],
                                "generationConfig": {"thinkingConfig": {"includeThoughts": False,
                                                                        "thinkingBudget": 0}}},
                    "formatted_steps": reasoning,
                    "step_id": data_row["step_id"],
                    "reference": data_row["reference"],
                    "thinking": data_row["thinking"],
                    "answer": data_row["answer"],
                    "prompt": data_row["prompt"]
                }) + '\n')

    return batch_prediction_jsonl_path

def main(args: Namespace):
    rtype2def_str = ""
    if args.reasoning_kind_def_json:
        print("Loading reasoning kind definitions from JSON...")
        rtype2def = json.loads(args.reasoning_kind_def_json.read_text())
        rtype2def_str = get_rtype2def_str(rtype2def)

    print("Creating batch prediction from input JSONL...")
    jsonl_for_batch_upload = create_batch_prediction_input_jsonl(
        input_jsonl=args.input_jsonl,
        rtype2def_str=rtype2def_str,
        batch_prediction_jsonl_dir=args.local_input_dir,
        task = args.task
    )

    print("Uploading batch prediction JSONL to GCS...")
    gcs_jsonl_success = upload_to_gcs(jsonl_for_batch_upload, args.gcs_upload_path)
    if not gcs_jsonl_success:
        raise NotImplementedError

    batch_job = create_batch_job(
        model_name=args.model_name,
        input_uri=args.gcs_upload_path,
        output_uri=args.gcs_download_path
    )

    download_success = download_from_gcs(jsonl_path_for_download=args.gcs_download_path, batch_prediction_output_path=args.local_download_path)
    if not download_success:
        raise ValueError("Could not download predictions.jsonl from GCS")

if __name__ == "__main__":
    load_dotenv()
    args = setup_args()

    start_time = time.time()
    main(args)
    end_time = time.time()
    print(f"Elapsed time: {end_time - start_time:.2f} seconds")