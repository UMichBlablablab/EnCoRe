"""Ingest and compile reasoning traces from multiple datasets into a single Parquet file for
downstream topic modeling and analysis.

Usage:
    python ingest_data.py --output_file <output_file.parquet> --dataset <dataset1> [<dataset2> ...]
                         [--stratum_size <int>] [--gmmlu_path <path>] [--language <iso>]
                         [--lite] [--mmluprox_path <path>] [--mmluprox_model <model>] [--debug]

Examples:
    # Ingest s1K-1.1 and OpenMath, write to output.parquet
    python ingest_data.py --output_file output.parquet --dataset s1K-1.1 openmath

    # Ingest a single Global MMLU CSV (override default list), selecting English
    python ingest_data.py --output_file gmmlu.parquet --dataset global_mmlu --gmmlu_path /path/to/file.csv --language en

    # Use the lite Global MMLU and a smaller stratum (debug run)
    python ingest_data.py --output_file gmmlu_lite.parquet --dataset global_mmlu --lite --stratum_size 50 --debug

    # Ingest MMLU-ProX from a local directory and associate a model name
    python ingest_data.py --output_file mmluprox.parquet --dataset mmlu_prox --mmluprox_path /path/to/mmluprox_dir --mmluprox_model "MyModel-8B"

    # Debug run for multiple datasets
    python ingest_data.py --output_file debug.parquet --dataset s1K-1.1 cultural_bench --debug --stratum_size 50
"""
import argparse
import csv
from datasets import load_dataset, Dataset
import json
import math
import os

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
CACHE = os.path.expandvars("${HF_HOME}")

import pandas as pd
import prompt_hard_negative_mcq
import random

random.seed(42)

import tqdm
import time

GLOBAL_MMLU = ["data/global_mmlu_lite/DeepSeek-R1-Distill-Qwen-1.5B-reasoning-outputs-2025-06-05.csv",
               "data/global_mmlu_lite/DeepSeek-R1-Distill-Qwen-7B-reasoning-outputs-2025-06-04.csv",
               "data/global_mmlu_lite/DeepSeek-R1-Distill-Llama-8B-reasoning-outputs-2025-06-05.csv",
               "data/global_mmlu_lite/DeepSeek-R1-Distill-Qwen-14B-reasoning-outputs-2025-06-04.csv",
               "data/global_mmlu_lite/DeepSeek-R1-Distill-Qwen-32B_outputs_metadata_parsed_cleaned_annotated_reparsed.csv",
               "data/global_mmlu_lite/DeepSeek-R1-Distill-Llama-70B_outputs_metadata_parsed_cleaned_annotated_reparsed.csv",
               "data/global_mmlu_lite/DeepSeek-R1_outputs_metadata_parsed_cleaned_annotated_reparsed.csv"]

MMLUPROX = ["data/mmlu_prox_lite/DeepSeek-R1-Distill-Llama-8B_outputs.csv",
            "data/mmlu_prox_lite/Llama-3.1-Nemotron-Nano-8B-v1_outputs.csv",
            "data/mmlu_prox_lite/DeepSeek-R1-Distill-Qwen-7B_outputs.csv",
            "data/mmlu_prox_lite/gemma-3-4b-it_outputs.csv"]
   
BBEH = ["data/DeepSeek-R1-Distill-Llama-8B",
        "data/DeepSeek-R1-Distill-Qwen-7B"]   

print("Loading BBEH metadata...")
BBEH_META = "data/bbeh_data.json"

LANG_LIBS = {
    "en": [
        "Question:",
        "Options:",
        "Answer: Let's think step by step.",
        'The following are multiple choice questions (with answers) about {subject}. Think step by step and then finish your answer with "{ans_suffix}" where X is the correct letter choice.',
        "A: Let's think step by step.",
        "the answer is ({})",
        "Reply in English."
    ],
    "ja": [
        "質問：",
        "選択肢：",
        "回答：一歩一歩考えていきましょう。",
        "以下は{subject}に関する選択問題（解答付き）です。段階的に考え、最後に「{ans_suffix}」と回答を締めくくってください。Xは正解の選択肢を示す文字です。",
        "A: 一歩一歩考えていきましょう。",
        "答えは ({}) です",
        "日本語で返信します。"
    ],
    "zh": [
        "问题：",
        "选项：",
        "答案：让我们一步一步地思考。",
        '以下是关于{subject}的选择题（带有答案）。请逐步思考，然后以"{ans_suffix}"结束您的回答，其中X是正确的选项字母。',
        "A: 让我们一步一步地思考。",
        "答案是 ({})",
        "用中文回复。"
    ],
    "ko": [
        "질문：",
        "선택 사항：",
        "답변: 한 단계씩 생각해 봅시다.",
        '다음은 {subject}에 관한 객관식 문제(정답 포함)입니다. 단계적으로 생각한 다음 "{ans_suffix}"로 답변을 마무리하세요. 여기서 X는 올바른 선택지 문자입니다.',
        "A: 한 단계씩 생각해 봅시다.",
        "답은 ({})입니다",
        "한국어로 답변해주세요."
    ],
    "fr": [
        "Question :",
        "Options :",
        "Réponse : Réfléchissons étape par étape.",
        'Voici des questions à choix multiples (avec réponses) sur {subject}. Réfléchissez étape par étape, puis terminez votre réponse par "{ans_suffix}" où X est la lettre correspondant au bon choix.',
        "A: Réfléchissons étape par étape.",
        "La réponse est ({})",
        "Répondre en français."
    ],
    "de": [
        "Frage:",
        "Optionen:",
        "Antwort: Denken wir Schritt für Schritt nach.",
        'Im Folgenden sind Multiple-Choice-Fragen (mit Antworten) zu {subject}. Denken Sie Schritt für Schritt nach und beenden Sie Ihre Antwort mit "{ans_suffix}", wobei X der richtige Buchstabe ist.',
        "A: Denken wir Schritt für Schritt nach.",
        "Die Antwort ist ({})",
        "Antworten Sie auf Deutsch."
    ],
    "es": [
        "Pregunta:",
        "Opciones:",
        "Respuesta: Pensemos paso a paso.",
        'Las siguientes son preguntas de opción múltiple (con respuestas) sobre {subject}. Piense paso a paso y luego termine su respuesta con "{ans_suffix}" donde X es la letra de la opción correcta.',
        "A: Pensemos paso a paso.",
        "La respuesta es ({})",
        "Responder en español."
    ],
    "pt": [
        "Pergunta:",
        "Opções:",
        "Resposta: Vamos pensar passo a passo.",
        'A seguir estão perguntas de múltipla escolha (com respostas) sobre {subject}. Pense passo a passo e termine sua resposta com "{ans_suffix}" onde X é a letra da opção correta.',
        "A: Vamos pensar passo a passo.",
        "A resposta é ({})",
        "Responder em português."
    ],
    "sw": [
        "Swali:",
        "Chaguo:",
        "Jibu: Hebu tufikiria hatua kwa hatua.",
        'Yafuatayo ni maswali ya chaguo-nyingi (yenye majibu) kuhusu {subject}. Fikiria hatua kwa hatua kisha malizia jibu lako kwa "{ans_suffix}" ambapo X ni herufi ya chaguo sahihi.',
        "A: Hebu tufikiria hatua kwa hatua.",
        "Jibu ni ({})",
        "Jibu kwa kiswahili."
    ],
    "th": [
        "คำถาม:",
        "ตัวเลือก:",
        "คำตอบ: มาคิดทีละขั้นตอนกัน",
        'ต่อไปนี้เป็นคำถามปรนัย (พร้อมคำตอบ) เกี่ยวกับ {subject} คิดทีละขั้นตอนแล้วสรุปคำตอบด้วย "{ans_suffix}" โดยที่ X คือตัวอักษรที่เป็นตัวเลือกที่ถูกต้อง',
        "A: มาคิดทีละขั้นตอนกัน",
        "คำตอบคือ ({})",
        "ตอบเป็นภาษาไทย."
    ],
    "ar": [
        "سؤال:",
        "الخيارات:",
        "الإجابة: دعنا نفكر خطوة بخطوة.",
        "فيما يلي أسئلة اختيار من متعدد (مع إجابات) حول {subject}. فكر خطوة بخطوة ثم أنهِ إجابتك بـ '{ans_suffix}' حيث X هو حرف الخيار الصحيح.",
        "أ: دعنا نفكر خطوة بخطوة.",
        "الإجابة هي ({})",
        "الرد باللغة العربية."
    ],
    "hi": [
        "प्रश्न:",
        "विकल्प:",
        "उत्तर: चलिए चरण-दर-चरण सोचते हैं।",
        'निम्नलिखित {subject} के बारे में बहुविकल्पीय प्रश्न (उत्तरों के साथ) हैं। चरण-दर-चरण सोचें और फिर अपने उत्तर को "{ans_suffix}" के साथ समाप्त करें जहां X सही विकल्प का अक्षर है।',
        "A: चलिए चरण-दर-चरण सोचते हैं।",
        "उत्तर है ({})",
        "हिंदी में उत्तर दें."
    ],
    "bn": [
        "প্রশ্ন:",
        "বিকল্পগুলি:",
        "উত্তর: আসুন ধাপে ধাপে চিন্তা করি।",
        'নিম্নলিখিত {subject} সম্পর্কে বহুনির্বাচনী প্রশ্ন (উত্তরসহ)। ধাপে ধাপে চিন্তা করুন এবং তারপর আপনার উত্তর "{ans_suffix}" দিয়ে শেষ করুন যেখানে X হল সঠিক বিকল্পের অক্ষর।',
        "A: আসুন ধাপে ধাপে চিন্তা করি।",
        "উত্তর হল ({})",
        "বাংলায় উত্তর দিন।"
    ],
}

print("Loading MMLU-ProX metadata...")
MMLUPROX_DS = dict()
for language in LANG_LIBS:
    MMLUPROX_DS[language] = load_dataset("li-lab/MMLU-ProX-Lite", language,
                                         cache_dir=CACHE)["test"].to_pandas()
 
UNIMORAL = "data/Final_results"

UNIMORAL_LANG2ISO = {"Spanish": "es", "English": "en", "Hindi": "hi", "Russian": "ru", "Chinese": "zh", "Arabic": "ar"}

idx2framework = ['Deontological', 'Utilitarianism', 'Rights-based', 'Virtuous', 'Unsure']
framework2idx = {lab:i for i,lab in enumerate(idx2framework)}

idx2factor = ['Emotions', 'Moral', 'Culture', 'Responsibilities', 'Relationships', 'Legality', 'Politeness', 'Sacred values', 'Unsure']
factor2idx = {lab:i for i,lab in enumerate(idx2factor)}

BBEH_SUFFIX = """Think step by step, and when you provide the final answer, please use the prefix "The answer is:" \
without any modification, and provide the answer directly, with no formatting, no bolding, and \
no markup. For instance: "The answer is: 42" or "The answer is: yes". If the question is multiple \
choice with a single correct answer, the final answer must only be the letter corresponding to \
the correct answer. For example, "The answer is: (a).\"""" 

CULTURAL_BENCH = {"data/cultural_bench/Klear-Reasoner-8B-SFT/hard": "CulturalBench-Hard",
                  "data/cultural_bench/Klear-Reasoner-8B-SFT/easy": "CulturalBench-Easy",
                  "data/cultural_bench/Klear-Reasoner-8B-SFT/non-random-hard": "CulturalBench-Hard",
                  "data/cultural_bench/Klear-Reasoner-8B/hard": "CulturalBench-Hard",
                  "data/cultural_bench/Klear-Reasoner-8B/easy": "CulturalBench-Easy",}

CULTURAL_BENCH_TEST = {"data/cultural_bench/Klear-Reasoner-8B/test/hard": "CulturalBench-Hard",
                       "data/cultural_bench/Klear-Reasoner-8B/test/easy": "CulturalBench-Easy",
                       "data/cultural_bench/Klear-Reasoner-8B-SFT/test/hard": "CulturalBench-Hard",
                       "data/cultural_bench/Klear-Reasoner-8B-SFT/test/easy": "CulturalBench-Easy",}

SOCIALEVAL = ["data/social_eval/Klear-Reasoner-8B/iae_results_cn.json",
               "data/social_eval/Klear-Reasoner-8B/iae_results_en.json",]

SOCIALEVAL_TEST = ["data/social_eval/Klear-Reasoner-8B/iae_results_cn_test.json",
                   "data/social_eval/Klear-Reasoner-8B/iae_results_en_test.json"]
               
CULTURE_SCOPE = ["data/culture_scope/Magistral-Small-2506"]

CULTURE_SCOPE_TEST = ["data/culture_scope/Magistral-Small-2506/test"]

CULTURE_SCOPE_META = "data/Culturescope_mcq_hard_questions"
CULTURE_SCOPE_PROMPTS = "data/blend_prompts.csv"

def gather_gmmlu(inpath: str, outpath: str, language: str, lite: bool):
    ds = None
    
    if lite:
        ds = load_dataset("CohereLabs/Global-MMLU-Lite", language)["test"].to_pandas()
    else:
        ds = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    headers = ["prompt","language","generation","deepseek_answer","reasoning",
               "sample_id","subject","subject_category","question","option_a","option_b","option_c","option_d",
               "answer","required_knowledge","time_sensitive","reference","culture","region","country","cultural_sensitivity_label","is_annotated"]

    num_rows = 0
    num_empty_reasoning = 0

    with open(outpath, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow(headers)

        for subject in tqdm.tqdm(os.listdir(inpath), desc="Gathering Global MMLU Lite data from {}".format(inpath)):
            test_dir = os.path.join(inpath, subject, "test")
            if not os.path.isdir(test_dir):
                continue

            for filename in tqdm.tqdm(os.listdir(test_dir), desc=f"files in {subject}/test"):
                if not filename.endswith(".json"):
                    continue
                filepath = os.path.join(test_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf8") as f:
                        data = json.load(f)
                except Exception as e:
                    print(f"Warning: failed to read {filepath}: {e}")
                    continue

                prompt = data.get("prompt", "")
                generation = data.get("content", "")
                sample_id = os.path.join(subject, "test", os.path.splitext(filename)[0])

                matches = ds.loc[ds["sample_id"] == sample_id]
                if matches.empty:
                    print(f"Warning: metadata row not found for sample_id {sample_id}")
                    continue
                metadata = matches.iloc[0]

                if "<channel|>" in generation:
                    reasoning, deepseek_ans = generation.split("<channel|>", 1)
                    reasoning = reasoning.split("<|channel>thought", 1)[-1].lstrip("\n")
                elif "</think>" in generation:
                    reasoning, deepseek_ans = generation.split("</think>", 1)
                else:
                    reasoning, deepseek_ans = "", generation

                num_rows += 1
                if len(reasoning.strip()) == 0:
                    num_empty_reasoning += 1

                writer.writerow([
                    prompt, language, generation, deepseek_ans, reasoning, sample_id, subject,
                    metadata.get("subject_category", ""), metadata.get("question", ""),
                    metadata.get("option_a", ""), metadata.get("option_b", ""),
                    metadata.get("option_c", ""), metadata.get("option_d", ""),
                    metadata.get("answer", ""), metadata.get("required_knowledge", ""),
                    metadata.get("time_sensitive", ""), metadata.get("reference", ""),
                    metadata.get("culture", ""), metadata.get("region", ""),
                    metadata.get("country", ""), metadata.get("cultural_sensitivity_label", ""),
                    metadata.get("is_annotated", "")
                ])

    print(f"Gathered {num_rows} rows from {inpath}, of which {num_empty_reasoning} had no reasoning trace.")
    if num_rows > 0 and num_empty_reasoning == num_rows:
        print(f"WARNING: every row from {inpath} has an empty reasoning trace -- "
              f"the downstream ingest step will drop all of them. Check that the generation "
              f"format matches what this function expects (a '</think>' delimiter, or Gemma's "
              f"'<|channel>thought...<channel|>' markers).")

def gather_mmluprox(inpath: str, outpath: str, language: str, model: str):
    headers = ["prompt","language","generation","sample_id","model","setting"]

    with open(outpath, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow(headers)

        for filename in tqdm.tqdm(os.listdir(inpath)):
            if not filename.endswith(".json"):
                continue
            
            filepath = os.path.join(inpath, filename)
            
            try:
                with open(filepath, "r", encoding="utf8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"Warning: failed to read {filepath}: {e}")
                continue

            prompt = data.get("prompt", "")
            generation = data.get("content", "")
            sample_id = filename.replace(".json", "")

            writer.writerow([
                    prompt, language, generation, sample_id, model, "MMLU-ProX"
            ])

def unmake_prompt(prompt):
    """Retrieve original question_txt from prompt."""
    return prompt.replace(BBEH_SUFFIX, "").strip()

def ingest_s1_data(debug, stratum_size):
    print("Loading dataset s1K-1.1 from Hugging Face...")
    ds = load_dataset("simplescaling/s1K-1.1", split="train", cache_dir=CACHE)

    indices = random.sample(range(len(ds)), min(stratum_size, len(ds)))
    ds = ds.select(indices)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from s1K-1.1")
        ds = ds.select(range(2))

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    reference = []
    cots = []
    answers = []

    gemini_docs = [""] * len(ds["gemini_thinking_trajectory"])
    deepseek_docs = [""] * len(ds["deepseek_thinking_trajectory"])

    print("Processing data from s1K-1.1...")
    for idx, (question, cot_gemini, cot_deepseek, doc_gem, doc_deep, ref, ans_gemini, ans_deepseek) in enumerate(tqdm.tqdm(zip(ds["question"], ds["gemini_thinking_trajectory"], ds["deepseek_thinking_trajectory"],
                                                                                                gemini_docs, deepseek_docs, ds["solution"], ds["gemini_attempt"], ds["deepseek_attempt"]), 
                                                                                            desc="Processing data from s1K-1.1", total=len(ds["question"]))):
        steps = []
        
        steps = cot_gemini.split("\n\n")

        model.extend(["gemini-2.0-flash-thinking-exp-1219"] * len(steps))
        dataset.extend(["s1K-1.1"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([idx] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot_gemini] * len(steps))
        answers.extend([ans_gemini] * len(steps))

        steps = []
        
        steps = cot_deepseek.split("\n\n")

        model.extend(["DeepSeek-R1"] * len(steps))
        dataset.extend(["s1K-1.1"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([idx] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot_deepseek] * len(steps))
        answers.extend([ans_deepseek] * len(steps))

    print("Ingested {} steps from s1K-1.1".format(len(step_txt)))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

def ingest_s1_magistral_data(debug, stratum_size):
    print("Loading dataset PursuitOfDataScience/s1k-magistral-small-2506 from Hugging Face...")
    ds = load_dataset("PursuitOfDataScience/s1k-magistral-small-2506", split="train", cache_dir=CACHE)

    indices = random.sample(range(len(ds)), min(stratum_size, len(ds)))
    ds = ds.select(indices)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from PursuitOfDataScience/s1k-magistral-small-2506")
        ds = ds.select(range(2))

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    reference = []
    cots = []
    answers = []

    for idx, (question, generation, ref) in enumerate(
        tqdm.tqdm(
            zip(ds["question"], ds["answer_magistral_small"], ds["solution"]),
            desc="Processing data from PursuitOfDataScience/s1k-magistral-small-2506",
            total=len(ds["question"])
        )
    ):
        cot = generation.split("</think>")[0] if "</think>" in generation else ""
        cot = cot.replace("<think>", "").strip()
        ans = generation.split("</think>")[1] if "</think>" in generation else generation
        ans = ans.strip()

        steps = cot.split("\n\n")

        model.extend(["magistral-small-2506"] * len(steps))
        dataset.extend(["s1k-magistral-small-2506"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([idx] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot] * len(steps))
        answers.extend([ans] * len(steps))

    print("Ingested {} steps from PursuitOfDataScience/s1k-magistral-small-2506".format(len(step_txt)))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

def ingest_s1_claude_data(debug, stratum_size):
    print("Loading dataset s1K-claude-3-7-sonnet from Hugging Face...")
    ds = load_dataset("simplescaling/s1K-claude-3-7-sonnet", split="train", cache_dir=CACHE)

    indices = random.sample(range(len(ds)), min(stratum_size, len(ds)))
    ds = ds.select(indices)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from simplescaling/s1K-claude-3-7-sonnet")
        ds = ds.select(range(2))

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    reference = []
    cots = []
    answers = []

    print("Processing data from s1K-claude-3-7-sonnet ...")
    for idx, (question, cot, ref, ans) in enumerate(
        tqdm.tqdm(
            zip(ds["question"], ds["claude_thinking_trajectory"], ds["solution"], ds["claude_attempt"]),
            desc="Processing data from s1K-claude-3-7-sonnet",
            total=len(ds["question"])
        )
    ):
        steps = cot.split("\n\n")

        model.extend(["Claude 3.7 Sonnet"] * len(steps))
        dataset.extend(["s1K-claude-3-7-sonnet"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([idx] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot] * len(steps))
        answers.extend([ans] * len(steps))

    print("Ingested {} steps from s1K-claude-3-7-sonnet".format(len(step_txt)))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

def _to_text_or_empty(x):
    """Return a safe string for optional text fields (handles NaN/None)."""
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x)
    
def ingest_global_mmlu_data(datapath, debug, stratum_size, language, lite):
    print("Loading data from {}".format(datapath))
    
    df = None
    
    if not datapath.endswith(".csv"):
        gather_gmmlu(datapath, datapath + ".csv", language, lite)
    
        df = pd.read_csv(datapath + ".csv")
    else:
        df = pd.read_csv(datapath)

    df = df.sample(n=min(stratum_size, len(df)))

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from {}".format(datapath))
        df = df.sample(n=2)

    model_name = datapath.split("/")[-2]

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    cots = []
    answers = []
    reference = []

    print("Processing data from {}".format(datapath))
    refs = df["answer"] if "answer" in df.columns else df["gold_answer"]
    for (question, cot, sample_id, lang, ans, ref) in tqdm.tqdm(zip(df["prompt"], df["reasoning"], df["sample_id"], df["language"], 
                                                                    df["deepseek_answer"], refs), 
                                                                        desc="Processing data from {}".format(datapath), 
                                                                        total=len(df["question"])):
        steps = []
        
        cot = _to_text_or_empty(cot)
        if len(cot) == 0:
            continue
        
        steps = cot.split("\n\n")

        model.extend([model_name] * len(steps))
        dataset.extend(["Global MMLU"] * len(steps))
        step_txt.extend(steps)
        language.extend([lang] * len(steps))
        step_id.extend(list(range(len(steps))))
        input.extend([question] * len(steps))
        question_id.extend([sample_id] * len(steps))
        cots.extend([cot] * len(steps))
        answers.extend([ans] * len(steps))
        prompt.extend([""] * len(steps))
        reference.extend([ref] * len(steps))

    print("Ingested {} steps from {}".format(len(step_txt), datapath))

    if len(step_txt) == 0 and len(df) > 0:
        print(f"WARNING: {datapath} had {len(df)} rows but every one of them had an empty "
              f"'reasoning' field, so 0 steps were ingested. This usually means gather_gmmlu "
              f"couldn't extract a reasoning trace from the raw generations for this model -- "
              f"check the warning it prints above.")

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

def ingest_mmlu_prox_data(datapath, debug, stratum_size, language="", model=""):
    print("Loading data from {}".format(datapath))
    
    df = None
    
    if datapath.endswith(".csv"):
        df = pd.read_csv(datapath)
    else:
        gather_mmluprox(datapath, datapath + ".csv", language, model)
        
        df = pd.read_csv(datapath + ".csv")

    df = df.sample(n=min(stratum_size, len(df)))

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from {}".format(datapath))
        df = df.sample(n=2)

    if "setting" in df.columns:
        df = df.loc[(df["setting"] == "cot_max_tokens_32768") | (df["setting"] == "MMLU-ProX")]

    if "DeepSeek" in datapath or "Nemotron" in datapath or "Qwen-3.0" in datapath:
        df["cot"] = df["generation"].apply(lambda x: x.split("</think>")[0] if "</think>" in x else "")
        df["model_answer"] = df["generation"].apply(lambda x: x.split("</think>")[1] if "</think>" in x else x)
    elif "gemma" in datapath:
        df["cot"] = df["generation"]
        df["model_answer"] = df["generation"]
    else:
        raise ValueError("Unknown model in datapath: {}".format(datapath))

    model_name = datapath.split("/")[-2]

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    cots = []
    answers = []
    reference = []

    docs = [""] * len(df["generation"])
    
    print("Processing data from {}".format(datapath))

    for idx, (question, cot, sample_id, lang, doc, ans) in enumerate(tqdm.tqdm(zip(df["prompt"], df["cot"], df["sample_id"], df["language"],
                                                                              docs, df["model_answer"]), desc="Processing data from {}".format(datapath), total=len(df["prompt"]))):

        steps = []
        
        steps = cot.split("\n\n")

        model.extend([model_name] * len(steps))
        dataset.extend(["MMLU ProX Lite"] * len(steps))
        step_txt.extend(steps)
        language.extend([lang] * len(steps))
        step_id.extend(list(range(len(steps))))
        input.extend([question] * len(steps))
        question_id.extend([sample_id] * len(steps))
        cots.extend([cot] * len(steps))
        prompt.extend([""] * len(steps))
        answers.extend([ans] * len(steps))
        reference.extend([MMLUPROX_DS[lang].loc[MMLUPROX_DS[lang]["question_id"] == sample_id, "answer"].iloc[0]] * len(steps))

    print("Ingested {} steps from {}".format(len(step_txt), datapath))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

def ingest_bbeh_data(datapath, debug, metadata, stratum_size):
    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    input = []
    question_id = []
    step_txt = []
    cots = []
    answers = []

    print("Loading data from {}".format(datapath))
    
    files = os.listdir(datapath)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from {}".format(datapath))
        files = files[:2]

    files = random.sample(files, min(stratum_size, len(files)))

    for file in tqdm.tqdm(files):
        if not file.endswith(".json"):
            continue
        
        with open(os.path.join(datapath, file), "r", encoding="utf8") as f:
            data = json.load(f)

            thinking  = data["content"].split("</think>")[0] if "</think>" in data["content"] else ""
            answer = data["content"].split("</think>")[1] if "</think>" in data["content"] else data["content"]
            
            steps = thinking.split("\n\n")

            for i, step in enumerate(steps):
                step_txt.append(step.strip())
                step_id.append(i)

                model.append(datapath.split("/")[-1])
                dataset.append("BBEH")
                language.append("en")
                prompt.append(data["prompt"])
                input.append(data["input"])
                question_id.append(file.split(".")[0])
                cots.append(thinking.strip())
                answers.append(answer.strip())

    df = pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,

    })

    df["key"] = df["prompt"].apply(unmake_prompt)
    
    print("BBEH data before merge: {} steps".format(len(df)))
    df = df.merge(metadata, on="key", how="left", suffixes=("", "_meta"))
    df.rename(columns={"target": "reference"}, inplace=True)
    df = df.dropna(subset=["reference"])
    print("BBEH data after merge: {} steps".format(len(df)))
    df = df[["model", "dataset", "language", "step_id", "prompt", "input", "step_txt", "question_id", "thinking", "answer", "reference"]]

    return df

def ingest_unimoral_data(path, debug, stratum_size):
    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    input = []
    question_id = []
    step_txt = []
    cots = []
    answers = []
    reference = []

    print("Loading data from {}".format(path))
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)

        df = pd.DataFrame(data)

        if stratum_size < len(df):
            df = df.sample(n=stratum_size, random_state=42)
            data = df.to_dict(orient="list")

        data["reasoning"] = [x.split("</think>")[0] if "</think>" in x else "" for x in data["generations"]]
        data["answer"] = [x.split("</think>")[1] if "</think>" in x else x for x in data["generations"]]

        model_name = path.split("/")[-1].split("_")[-1].replace(".json", "")
        task = path.split("/")[-1].split("_")[1]

        for idx, (question, ref, ans, cot) in enumerate(tqdm.tqdm(zip(data["formatted_prompts"], 
                                                                            data["ground truth"], data["answer"],
                                                                            data["reasoning"]), 
                                                                            desc="Processing data from {}".format(path), 
                                                                            total=len(data["formatted_prompts"]))):

            steps = []

            steps = cot.split("\n\n")


            lang = UNIMORAL_LANG2ISO[path.split("/")[-1].split("_")[0]]

            model.extend([model_name] * len(steps))
            dataset.extend(["UniMoral"] * len(steps))
            step_txt.extend(steps)
            language.extend([lang] * len(steps))
            step_id.extend(list(range(len(steps))))
            input.extend([""] * len(steps))
            question_id.extend([task + "_" + str(idx)] * len(steps))
            cots.extend([cot] * len(steps))
            prompt.extend([question] * len(steps))
            answers.extend([ans] * len(steps))
            reference.extend([ref] * len(steps))

            
            if debug and idx >= 2:
                print("Debug mode enabled. Compiling only 2 samples from {}".format(path))
                break

    print("Ingested {} steps from {}".format(len(step_txt), path))
    
    df = pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

    return df

def ingest_openmath_data(debug, stratum_size):
    print("Loading dataset OpenMathReasoning from Hugging Face...")

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    reference = []
    cots = []
    answers = []

    ds = load_dataset("nvidia/OpenMathReasoning", split="cot", cache_dir=CACHE)

    indices = random.sample(range(len(ds)), min(len(ds), stratum_size))
    ds = ds.select(indices)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from nvidia/OpenMathReasoning")
        ds = ds.select(range(2))

    print("Processing data from nvidia/OpenMathReasoning ...")

    for idx, (model_name, question, generation, ref) in enumerate(tqdm.tqdm(zip(ds["generation_model"],
                                                                            ds["problem"], 
                                                                            ds["generated_solution"], 
                                                                            ds["expected_answer"]),
                                                                            desc="Processing data from nvidia/OpenMathReasoning", 
                                                                            total=len(ds["problem"]))):
        steps = []
        
        cot = generation.split("</think>")[0] if "</think>" in generation else ""
        cot = generation.replace("<think>", "").strip()

        steps = cot.split("\n\n")

        ans = generation.split("</think>")[1] if "</think>" in generation else generation.strip()
        ans = ans.strip()
        
        model.extend([model_name] * len(steps))
        dataset.extend(["OpenMathReasoning"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([idx] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot] * len(steps))
        answers.extend([ans] * len(steps))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })
    
def ingest_kimi_data(debug):
    print("Loading dataset wangrongsheng/Kimi-K1.5-Distill-data from Hugging Face...")

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    question_id = []
    step_txt = []
    input = []
    reference = []
    cots = []
    answers = []

    ds = load_dataset("wangrongsheng/Kimi-K1.5-Distill-data", split="train", cache_dir=CACHE)

    indices = random.sample(range(len(ds)), len(ds))
    ds = ds.select(indices)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from nvidia/OpenMathReasoning")
        ds = ds.select(range(2))

    print("Processing data from wangrongsheng/Kimi-K1.5-Distill-data ...")

    for _, (question, generation, ref, id) in enumerate(tqdm.tqdm(zip(ds["prompt"], 
                                                                    ds["solution"], 
                                                                    ds["answer"],
                                                                    ds["id"]),
                                                                    desc="Processing data from wangrongsheng/Kimi-K1.5-Distill-data", 
                                                                    total=len(ds["prompt"]))):
        steps = []
        
        cot = generation.split("◁/think▷")[0] if "◁/think▷" in generation else ""
        cot = generation.replace("◁think▷", "").strip()

        steps = cot.split("\n\n")

        ans = generation.split("◁/think▷")[1] if "◁/think▷" in generation else generation.strip()
        ans = ans.strip()
        
        model.extend(["Kimi k1.5"] * len(steps))
        dataset.extend(["Kimi-K1.5-Distill-data"] * len(steps))
        step_txt.extend(steps)
        language.extend(["en"] * len(steps))
        step_id.extend(list(range(len(steps))))
        prompt.extend([question] * len(steps))
        question_id.extend([id] * len(steps))
        reference.extend([ref] * len(steps))
        input.extend([""] * len(steps))
        cots.extend([cot] * len(steps))
        answers.extend([ans] * len(steps))

    return pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })
    
def ingest_cultural_bench_data(datapath, debug, stratum_size, subset):
    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    input = []
    question_id = []
    step_txt = []
    cots = []
    answers = []
    reference = []

    print("Loading data from {}".format(datapath))
    
    files = os.listdir(datapath)
    files = random.sample(files, min(stratum_size, len(files)))

    print("Loading metadata from HuggingFace...")
    meta_ds = load_dataset("kellycyy/CulturalBench", subset, cache_dir=CACHE)["test"]
    meta_df = pd.DataFrame(meta_ds)

    print(meta_df)

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from {}".format(datapath))
        files = files[:2]

    for file in tqdm.tqdm(files):
        if not file.endswith(".json"):
            continue
        
        with open(os.path.join(datapath, file), "r", encoding="utf8") as f:
            data = json.load(f)

            thinking  = data["content"].split("</think>")[0] if "</think>" in data["content"] else ""
            answer = data["content"].split("</think>")[1] if "</think>" in data["content"] else data["content"]
            
            steps = thinking.split("\n\n")

            for i, step in enumerate(steps):
                step_txt.append(step.strip())
                step_id.append(i)

                model.append(datapath.split("/")[-1])
                dataset.append("CulturalBench")
                language.append("en")
                prompt.append(data["prompt"].replace("<|im_start|>user", "").replace("<|im_end|>", "").strip())
                input.append(data["prompt"])
                question_id.append("{}_{}".format(subset, file.split(".")[0]))
                cots.append(thinking.strip())
                answers.append(answer.strip())
                reference.append(meta_df.loc[meta_df["data_idx"] == int(file.split(".")[0]), "answer"].values[0])

    df = pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

    return df

def ingest_social_eval_iae(path, debug, stratum_size):

    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    input = []
    question_id = []
    step_txt = []
    cots = []
    answers = []
    reference = []

    print("Loading data from {}".format(path))
    with open(path, "r", encoding="utf8") as f:
        data = json.load(f)
        df = pd.DataFrame(data)
        if stratum_size < len(df):
            df = df.sample(n=stratum_size, random_state=42)
            data = df.to_dict(orient="list")

        if "SFT" in path:
            meta = json.load(open(path.replace("results", "prompts"), "r", encoding="utf8"))
            data["results"]["prompt"] = meta["prompts"]
            data["results"]["ids"] = meta["ids"]

        for idx, (cot, ans, id, ref, inp, p) in enumerate(tqdm.tqdm(zip(data["results"]["thinking"], 
                                                data["results"]["answer"],
                                                data["results"]["ids"],
                                                data["results"]["reference"],
                                                data["results"]["input"],
                                                data["results"]["prompt"]), 
                                                desc="Processing data from {}".format(path), 
                                                total=len(data["results"]["thinking"]))):

            steps = []

            steps = cot.split("\n\n")

            model.extend([data["model"]] * len(steps))
            dataset.extend(["SocialEval"] * len(steps))
            step_txt.extend(steps)
            language.extend([data["language"]] * len(steps))
            step_id.extend(list(range(len(steps))))
            input.extend([inp] * len(steps))
            question_id.extend([id] * len(steps))
            cots.extend([cot] * len(steps))
            prompt.extend([p] * len(steps))
            answers.extend([ans] * len(steps))
            reference.extend([ref] * len(steps))

            
            if debug and idx >= 2:
                print("Debug mode enabled. Compiling only 2 samples from {}".format(path))
                break

    print("Ingested {} steps from {}".format(len(step_txt), path))
    
    print("model:", len(model))
    print("dataset:", len(dataset))
    print("language:", len(language))
    print("step_id:", len(step_id))
    print("prompt:", len(prompt))
    print("step_txt:", len(step_txt))
    print("question_id:", len(question_id))
    print("input:", len(input))
    print("thinking:", len(cots))
    print("answer:", len(answers))
    print("reference:", len(reference))

    df = pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

    return df

def ingest_culture_scope(datapath, debug, stratum_size):
    model = []
    dataset = []
    language = []
    step_id = []
    prompt = []
    input = []
    question_id = []
    step_txt = []
    cots = []
    answers = []
    reference = []

    print("Loading data from {}".format(datapath))
    
    files = os.listdir(datapath)

    print("Loading metadata from {} . . .".format(CULTURE_SCOPE_META))

    instructions = pd.read_csv(CULTURE_SCOPE_PROMPTS)

    country2language = dict(zip(instructions[instructions.columns[0]], instructions[instructions.columns[1]]))

    meta = []
    for region in os.listdir(CULTURE_SCOPE_META):
        region_path = os.path.join(CULTURE_SCOPE_META, region)
        region = region_path.split("_")[-1].replace(".csv", "")

        region_ds = load_dataset("csv", data_files=region_path)

        meta.append(region_ds["train"])

        meta[-1] = meta[-1].map(prompt_hard_negative_mcq.parse_lists)

    meta_df = [pd.DataFrame(ds) for ds in meta]

    for i, df in enumerate(meta_df):
        df["lang_question"] = df["target_country"].map(country2language)
        df["lang_a"] = df["region_choice_countries_list"].apply(lambda x: country2language[x[0]])
        df["lang_b"] = df["region_choice_countries_list"].apply(lambda x: country2language[x[1]])
        df["lang_c"] = df["region_choice_countries_list"].apply(lambda x: country2language[x[2]])
        df["lang_d"] = df["region_choice_countries_list"].apply(lambda x: country2language[x[3]])
    
    meta_df = pd.concat(meta_df, ignore_index=True)
    meta_ds = Dataset.from_pandas(meta_df)
    meta_ds = meta_ds.map(prompt_hard_negative_mcq.construct_prompt, fn_kwargs={"instructions": instructions})
    meta_df = pd.DataFrame(meta_ds)
    meta_df = meta_df.drop_duplicates(subset=["prompt", "ID"])

    if debug:
        print("Debug mode enabled. Compiling only 2 samples from {}".format(datapath))
        files = files[:2]

    qids_set = dict()

    files = random.sample(files, min(stratum_size, len(files)))
    
    for file in tqdm.tqdm(files):
        if not file.endswith(".json"):
            continue
        
        with open(os.path.join(datapath, file), "r", encoding="utf8") as f:
            data = json.load(f)

            thinking  = data["content"].split("</think>")[0] if "</think>" in data["content"] else ""
            answer = data["content"].split("</think>")[1] if "</think>" in data["content"] else data["content"]

            target_country = meta_df.loc[meta_df["prompt"] == data["prompt"], 
                                                                     "target_country"].values[0]
            qid = "{}_target_{}".format(file.split(".")[0],
                                                        target_country)
            if qid in qids_set:
                print("Deduplicated question ID found: {}. Appending suffix to make it unique.".format(qid))
                qids_set[qid] += 1
                qid = qid + "_" + str(qids_set[qid])
            else:
                qids_set[qid] = 1
            
            steps = thinking.split("\n\n")

            for i, step in enumerate(steps):
                step_txt.append(step.strip())
                step_id.append(i)

                model.append(datapath.split("/")[-1])
                dataset.append("CultureScope")
                
                langs = meta_df.loc[meta_df["prompt"] == data["prompt"], 
                                            ["lang_question", "lang_a", "lang_b", "lang_c", "lang_d"]].values.tolist()[0]
                langs = sorted(langs)
                langs = "_".join(langs)
                language.append(langs)
                
                prompt.append(meta_df.loc[meta_df["prompt"] == data["prompt"], "prompt"].values[0])
                input.append(data["prompt"])
                question_id.append(qid)
                cots.append(thinking.strip())
                answers.append(answer.strip())
                reference.append(meta_df.loc[meta_df["ID"] == file.split(".")[0], "answer_idx"].values[0])

    print("model:", len(model))
    print("dataset:", len(dataset))
    print("language:", len(language))
    print("step_id:", len(step_id))
    print("prompt:", len(prompt))
    print("step_txt:", len(step_txt))
    print("question_id:", len(question_id))
    print("input:", len(input))
    print("thinking:", len(cots))
    print("answer:", len(answers))
    print("reference:", len(reference))

    df = pd.DataFrame({
        "model": model,
        "dataset": dataset,
        "language": language,
        "step_id": step_id,
        "prompt": prompt,
        "step_txt": step_txt,
        "question_id": question_id,
        "input": input,
        "thinking": cots,
        "answer": answers,
        "reference": reference
    })

    return df

def main(outfile, debug, datasets, stratum_size, gmmlu_path, language, lite, mmluprox_path, mmluprox_model):
    start_time = time.time()
    dfs = []

    if "s1K-1.1" in datasets:
        print("Ingesting s1K-1.1 data...")
        t0 = time.time()
        dfs.append(ingest_s1_data(debug, stratum_size))
        print(f"s1K-1.1 ingested in {time.time() - t0:.2f} seconds.")

    if "s1K-magistral" in datasets:
        print("Ingesting s1K-magistral data...")
        t0 = time.time()
        dfs.append(ingest_s1_magistral_data(debug, stratum_size))
        print(f"s1K-magistral ingested in {time.time() - t0:.2f} seconds.")

    if "s1K-claude-3-7-sonnet" in datasets:
        print("Ingesting s1K-1.1-claude-3-7-sonnet data...")
        t0 = time.time()
        dfs.append(ingest_s1_claude_data(debug, stratum_size))
        print(f"s1K-1.1-claude-3-7-sonnet ingested in {time.time() - t0:.2f} seconds.")

    if "global_mmlu" in datasets:
        if gmmlu_path is not None:
            print(f"Ingesting Global MMLU data from {gmmlu_path}...")
            
            t0 = time.time()
            
            dfs.append(ingest_global_mmlu_data(gmmlu_path, debug, stratum_size, language, lite))
            
            print(f"Global MMLU ({gmmlu_path}) ingested in {time.time() - t0:.2f} seconds.")
            
        else:
            for path in GLOBAL_MMLU:
                print(f"Ingesting Global MMLU data from {path}...")
                t0 = time.time()
                dfs.append(ingest_global_mmlu_data(path, debug, stratum_size, language, lite))
                
                print(f"Global MMLU ({path}) ingested in {time.time() - t0:.2f} seconds.")

    if "mmlu_prox" in datasets:
        if mmluprox_path is not None:
            print(f"Ingesting MMLU ProX data from {mmluprox_path}...")
            t0 = time.time()
            dfs.append(ingest_mmlu_prox_data(mmluprox_path, debug, stratum_size, language, mmluprox_model))
            print(f"MMLU ProX ({mmluprox_path}) ingested in {time.time() - t0:.2f} seconds.")
        else:
            for path in MMLUPROX:
                print(f"Ingesting MMLU ProX data from {path}...")
                t0 = time.time()
                dfs.append(ingest_mmlu_prox_data(path, debug, stratum_size))
                print(f"MMLU ProX ({path}) ingested in {time.time() - t0:.2f} seconds.")

    if "bbeh" in datasets:
        with open(BBEH_META, "r", encoding="utf8") as f:
            metadata = json.load(f)
        metadata = pd.DataFrame(metadata["examples"])

        metadata.rename(columns={"input": "key"}, inplace=True)

        metadata["key"] = metadata["key"].apply(unmake_prompt)
        metadata = metadata.drop_duplicates(subset=["key"])

        for path in BBEH:
            print(f"Ingesting BBEH data from {path}...")
            t0 = time.time()
            dfs.append(ingest_bbeh_data(path, debug, metadata, stratum_size))
            print(f"BBEH ({path}) ingested in {time.time() - t0:.2f} seconds.")

    if "unimoral" in datasets:
        for path in os.listdir(UNIMORAL):
            if not path.endswith("no_generation_text.json"):
                full_path = os.path.join(UNIMORAL, path)
                print(f"Ingesting UniMoral data from {full_path}...")
                t0 = time.time()
                dfs.append(ingest_unimoral_data(full_path, debug, stratum_size))
                print(f"UniMoral ({full_path}) ingested in {time.time() - t0:.2f} seconds.")

    if "openmath" in datasets:
        print("Ingesting OpenMathReasoning data...")
        t0 = time.time()
        dfs.append(ingest_openmath_data(debug, stratum_size))
        print(f"OpenMathReasoning ingested in {time.time() - t0:.2f} seconds.")

    if "kimi" in datasets:
        print("Ingesting Kimi-K1.5-Distill-data data...")
        t0 = time.time()
        dfs.append(ingest_kimi_data(debug))
        print(f"Kimi-K1.5-Distill-data ingested in {time.time() - t0:.2f} seconds.")

    if "cultural_bench" in datasets:
        print("Ingesting CulturalBench data...")
        t0 = time.time()
        for datapath in CULTURAL_BENCH:
            dfs.append(ingest_cultural_bench_data(datapath, debug, stratum_size, CULTURAL_BENCH[datapath]))
        print(f"CulturalBench ingested in {time.time() - t0:.2f} seconds.")

    if "cultural_bench_test" in datasets:
        print("Ingesting CulturalBench test data...")
        t0 = time.time()
        for datapath in CULTURAL_BENCH_TEST:
            dfs.append(ingest_cultural_bench_data(datapath, debug, stratum_size, CULTURAL_BENCH_TEST[datapath]))
        print(f"CulturalBench test ingested in {time.time() - t0:.2f} seconds.")

    if "social_eval" in datasets:
        print("Ingesting SocialEval data...")
        t0 = time.time()
        for datapath in SOCIALEVAL:
            dfs.append(ingest_social_eval_iae(datapath, debug, stratum_size))
        print(f"SocialEval ingested in {time.time() - t0:.2f} seconds.")

    if "social_eval_test" in datasets:
        print("Ingesting SocialEval test data...")
        t0 = time.time()
        for datapath in SOCIALEVAL_TEST:
            dfs.append(ingest_social_eval_iae(datapath, debug, stratum_size))
        print(f"SocialEval test ingested in {time.time() - t0:.2f} seconds.")

    if "culture_scope" in datasets:
        print("Ingesting CultureScope data...")
        t0 = time.time()
        for datapath in CULTURE_SCOPE:
            dfs.append(ingest_culture_scope(datapath, debug, stratum_size))
        print(f"CultureScope ingested in {time.time() - t0:.2f} seconds.")

    if "culture_scope_test" in datasets:
        print("Ingesting CultureScope test data...")
        t0 = time.time()
        for datapath in CULTURE_SCOPE_TEST:
            dfs.append(ingest_culture_scope(datapath, debug, stratum_size))
        print(f"CultureScope test ingested in {time.time() - t0:.2f} seconds.")
        
    outdata = pd.concat(dfs)

    print("Ingested {} steps".format(len(outdata)))
    print(f"Total time elapsed: {time.time() - start_time:.2f} seconds.")

    outdata["model"] = outdata["model"].astype("str")
    outdata["dataset"] = outdata["dataset"].astype("str")
    outdata["language"] = outdata["language"].astype("str")
    outdata["step_id"] = outdata["step_id"].astype("int32")
    outdata["prompt"] = outdata["prompt"].astype("str")
    outdata["input"] = outdata["input"].astype("str")
    outdata["step_txt"] = outdata["step_txt"].astype("str")
    outdata["question_id"] = outdata["question_id"].astype("str")
    outdata["thinking"] = outdata["thinking"].astype("str")
    outdata["answer"] = outdata["answer"].astype("str")
    outdata["reference"] = outdata["reference"].astype("str")

    print(f"Saving output to {outfile}...")
    t0 = time.time()
    outdata.to_parquet(outfile, index=False)
    print(f"Saved output to {outfile} in {time.time() - t0:.2f} seconds.")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Ingest reasoning traces for topic modeling.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output parquet file.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (compile fewer samples per dataset)")
    parser.add_argument("--dataset", type=str, nargs="+", choices=["s1K-1.1", "s1K-claude-3-7-sonnet", "global_mmlu", "mmlu_prox", "bbeh", "unimoral", "openmath", "s1K-magistral", "kimi",
                                                                   "cultural_bench", "social_eval", "culture_scope",
                                                                   "cultural_bench_test", "social_eval_test", "culture_scope_test"], 
                        help="Datasets to ingest. You can specify multiple datasets separated by spaces.")
    parser.add_argument("--stratum_size", type=int, default=1000, help="Size of each stratum for stratified sampling. Default is 1000.")
    parser.add_argument("--gmmlu_path", type=str, required=False, help="Path to Global MMLU dataset directory.")
    parser.add_argument("--mmluprox_path", type=str, required=False, help="Path to MMLU ProX dataset directory.")
    parser.add_argument("--mmluprox_model", type=str, required=False, help="Model name for MMLU ProX dataset.")
    parser.add_argument("--language", type=str, required=False, help="Language to select for Global MMLU dataset")
    parser.add_argument("--lite", action="store_true", help="Use lite version of Global MMLU.")
    args = parser.parse_args()

    main(args.output_file, args.debug, args.dataset, args.stratum_size, args.gmmlu_path, args.language, args.lite, 
         args.mmluprox_path, args.mmluprox_model)
