# python annotate_accuracy.py <input_jsonl> <output_jsonl>
# Input jsonl should come from output of classify_reasoning_types_batch.py
import argparse
import ast
from bert_score import score
from datasets import load_dataset
import evaluate
import json
import numpy as np
import os
import pandas as pd
import re
import tqdm

from answer_parsing import mmlu_text_match_letter, parse_mmlu_letter
from global_piqa_prompts import parse_global_piqa_answer_letter

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")  # Set your Hugging Face cache directory
CACHE = os.path.expandvars("${HF_HOME}")  # Set your Hugging Face cache directory

print("Loading dataset s1K-1.1 from Hugging Face...")
S1K = load_dataset("simplescaling/s1K-1.1", split="train", cache_dir=CACHE).to_pandas()

S1K_MAGISTRAL = "data/s1k/s1k_magistral_correctness_annotations_2025_07_23.jsonl"

print("Loading s1K-claude-3-7-sonnet annotations from Hugging Face...")
S1K_CLAUDE = "data/s1k/s1k_claude_classification_data_2025_07_21.jsonl"

MMLU_PROX_LANG_LIBS = {
    "en": [
        "Question:",
        "Options:",
        "Answer: Let's think step by step.",
        'The following are multiple choice questions (with answers) about {subject}. Think step by step and then finish your answer with "{ans_suffix}" where X is the correct letter choice.',
        "A: Let's think step by step.",
        "the answer is ({})",
    ],
    "ja": [
        "質問：",
        "選択肢：",
        "回答：一歩一歩考えていきましょう。",
        "以下は{subject}に関する選択問題（解答付き）です。段階的に考え、最後に「{ans_suffix}」と回答を締めくくってください。Xは正解の選択肢を示す文字です。",
        "A: 一歩一歩考えていきましょう。",
        "答えは ({}) です",
    ],
    "zh": [
        "问题：",
        "选项：",
        "答案：让我们一步一步地思考。",
        '以下是关于{subject}的选择题（带有答案）。请逐步思考，然后以"{ans_suffix}"结束您的回答，其中X是正确的选项字母。',
        "A: 让我们一步一步地思考。",
        "答案是 ({})",
    ],
    "ko": [
        "질문：",
        "선택 사항：",
        "답변: 한 단계씩 생각해 봅시다.",
        '다음은 {subject}에 관한 객관식 문제(정답 포함)입니다. 단계적으로 생각한 다음 "{ans_suffix}"로 답변을 마무리하세요. 여기서 X는 올바른 선택지 문자입니다.',
        "A: 한 단계씩 생각해 봅시다.",
        "답은 ({})입니다",
    ],
    "fr": [
        "Question :",
        "Options :",
        "Réponse : Réfléchissons étape par étape.",
        'Voici des questions à choix multiples (avec réponses) sur {subject}. Réfléchissez étape par étape, puis terminez votre réponse par "{ans_suffix}" où X est la lettre correspondant au bon choix.',
        "A: Réfléchissons étape par étape.",
        "La réponse est ({})",
    ],
    "de": [
        "Frage:",
        "Optionen:",
        "Antwort: Denken wir Schritt für Schritt nach.",
        'Im Folgenden sind Multiple-Choice-Fragen (mit Antworten) zu {subject}. Denken Sie Schritt für Schritt nach und beenden Sie Ihre Antwort mit "{ans_suffix}", wobei X der richtige Buchstabe ist.',
        "A: Denken wir Schritt für Schritt nach.",
        "Die Antwort ist ({})",
    ],
    "es": [
        "Pregunta:",
        "Opciones:",
        "Respuesta: Pensemos paso a paso.",
        'Las siguientes son preguntas de opción múltiple (con respuestas) sobre {subject}. Piense paso a paso y luego termine su respuesta con "{ans_suffix}" donde X es la letra de la opción correcta.',
        "A: Pensemos paso a paso.",
        "La respuesta es ({})",
    ],
    "pt": [
        "Pergunta:",
        "Opções:",
        "Resposta: Vamos pensar passo a passo.",
        'A seguir estão perguntas de múltipla escolha (com respostas) sobre {subject}. Pense passo a passo e termine sua resposta com "{ans_suffix}" onde X é a letra da opção correta.',
        "A: Vamos pensar passo a passo.",
        "A resposta é ({})",
    ],
    "sw": [
        "Swali:",
        "Chaguo:",
        "Jibu: Hebu tufikiria hatua kwa hatua.",
        'Yafuatayo ni maswali ya chaguo-nyingi (yenye majibu) kuhusu {subject}. Fikiria hatua kwa hatua kisha malizia jibu lako kwa "{ans_suffix}" ambapo X ni herufi ya chaguo sahihi.',
        "A: Hebu tufikiria hatua kwa hatua.",
        "Jibu ni ({})",
    ],
    "th": [
        "คำถาม:",
        "ตัวเลือก:",
        "คำตอบ: มาคิดทีละขั้นตอนกัน",
        'ต่อไปนี้เป็นคำถามปรนัย (พร้อมคำตอบ) เกี่ยวกับ {subject} คิดทีละขั้นตอนแล้วสรุปคำตอบด้วย "{ans_suffix}" โดยที่ X คือตัวอักษรที่เป็นตัวเลือกที่ถูกต้อง',
        "A: มาคิดทีละขั้นตอนกัน",
        "คำตอบคือ ({})",
    ],
    "ar": [
        "سؤال:",
        "الخيارات:",
        "الإجابة: دعنا نفكر خطوة بخطوة.",
        "فيما يلي أسئلة اختيار من متعدد (مع إجابات) حول {subject}. فكر خطوة بخطوة ثم أنهِ إجابتك بـ '{ans_suffix}' حيث X هو حرف الخيار الصحيح.",
        "أ: دعنا نفكر خطوة بخطوة.",
        "الإجابة هي ({})",
    ],
    "hi": [
        "प्रश्न:",
        "विकल्प:",
        "उत्तर: चलिए चरण-दर-चरण सोचते हैं।",
        'निम्नलिखित {subject} के बारे में बहुविकल्पीय प्रश्न (उत्तरों के साथ) हैं। चरण-दर-चरण सोचें और फिर अपने उत्तर को "{ans_suffix}" के साथ समाप्त करें जहां X सही विकल्प का अक्षर है।',
        "A: चलिए चरण-दर-चरण सोचते हैं।",
        "उत्तर है ({})",
    ],
    "bn": [
        "প্রশ্ন:",
        "বিকল্পগুলি:",
        "উত্তর: আসুন ধাপে ধাপে চিন্তা করি।",
        'নিম্নলিখিত {subject} সম্পর্কে বহুনির্বাচনী প্রশ্ন (উত্তরসহ)। ধাপে ধাপে চিন্তা করুন এবং তারপর আপনার উত্তর "{ans_suffix}" দিয়ে শেষ করুন যেখানে X হল সঠিক বিকল্পের অক্ষর।',
        "A: আসুন ধাপে ধাপে চিন্তা করি।",
        "উত্তর হল ({})",
    ],
}

def parse_s1k_grades(path):
    """
    path is a jsonl file
    """
    parsed_data = []
    with open(path, 'r') as f:
        for line in f:
            data = json.loads(line)
            grade = data["response"]["candidates"][0]["content"]["parts"][0]["text"].strip()
            grade = [g.strip() for g in grade.split("\n") if g.strip()]
            grade = grade[-1]
            data["grade"] = grade

            parsed_data.append(data)
    
    return pd.DataFrame(parsed_data)

def get_correctness_s1k(entry):
    metadata = S1K.iloc[int(entry["id"])]

    # validation
    if metadata["question"] != entry["prompt"]:
        raise ValueError(f"Prompt mismatch for entry {entry['id']}: {metadata['question']} != {entry['prompt']}")
    
    if entry["model"] == "gemini-2.0-flash-thinking-exp-1219":
        return metadata["gemini_grade"] == "Yes"
    elif entry["model"] == "DeepSeek-R1":
        return metadata["deepseek_grade"] == "Yes"
    else:
        raise ValueError(f"Unknown model for s1k dataset: {entry['model']}")

def get_correctness_s1k_claude(entry, s1k_claude):
    metadata = s1k_claude.loc[(s1k_claude["id"] == entry["id"]) & (s1k_claude["model"] == entry["model"]) 
                                                             & (s1k_claude["dataset"] == entry["dataset"])
                                                             & (s1k_claude["language"] == entry["language"])
                                                             & (s1k_claude["prompt"] == entry["prompt"])
                                                             & (s1k_claude["thinking"] == entry["thinking"])
                                                             & (s1k_claude["answer"] == entry["answer"])]
    
    if len(metadata) != 1:
        raise ValueError(f"Expected exactly one metadata entry for {entry['id']}, found {len(metadata)}")
    
    return metadata["grade"].values[0] == "Yes" if not metadata.empty else False
    
def get_correctness_s1k_magistral(entry, s1k_mag):
    metadata = s1k_mag.loc[(s1k_mag["id"] == entry["id"]) & (s1k_mag["model"] == entry["model"]) 
                                                             & (s1k_mag["dataset"] == entry["dataset"])
                                                             & (s1k_mag["language"] == entry["language"])
                                                             & (s1k_mag["prompt"] == entry["prompt"])
                                                             & (s1k_mag["thinking"] == entry["thinking"])
                                                             & (s1k_mag["answer"] == entry["answer"])]
    
    if len(metadata) != 1:
        raise ValueError(f"Expected exactly one metadata entry for {entry['id']}, found {len(metadata)}")
    
    return metadata["grade"].values[0] == "Yes" if not metadata.empty else False

def get_correctness_global_mmlu(entry):
    """
    entry must have these fields:
    "answer": model's full answer text
    "reference": letter of correct answer choice
    "option_a".."option_d": the four options' text
    "language" (optional): Global MMLU config code, for native answer-noun
    matching (e.g. "sw", "am")
    Returns True/False if confidently parsed, otherwise np.nan.

    Parsing is tiered (see answer_parsing.parse_mmlu_letter /
    mmlu_text_match_letter): \\boxed{}/parenthesized letter, then an
    answer-announcing phrase (English or native), then -- only if neither
    tier finds a letter -- an exact match between the answer's text and one
    of the four options' text. No bare standalone capital A-J fallback: that
    alternative used to decide rows at barely-above-chance accuracy (see
    scripts/answer_parsing.py's parse_mmlu_letter docstring).
    """
    answer_letter = parse_mmlu_letter(entry["answer"], language=entry.get("language"))

    if not answer_letter:
        options = {"A": entry.get("option_a"), "B": entry.get("option_b"),
                   "C": entry.get("option_c"), "D": entry.get("option_d")}
        answer_letter = mmlu_text_match_letter(entry["answer"], options)

    if not answer_letter:
        print(f"Warning: No answer parsed from {entry['id']}: {entry['answer']}")
        return np.nan

    return str(entry["reference"]).strip().upper() == answer_letter

def get_correctness_global_piqa_nonparallel(entry):
    """
    entry must have these fields:
    "answer": model's full answer text
    "reference": index (0 or 1) of the correct answer choice
    "solution0"/"solution1" (optional): the two options' text, backing the
    exact-option-text fallback (see global_piqa_prompts.parse_global_piqa_answer_letter)
    Returns True/False if confidently parsed, otherwise np.nan.
    """
    # entries from the translated-instructions variant carry "instruction_language"; it is
    # absent (None) for all English-instruction results
    answer_letter = parse_global_piqa_answer_letter(
        entry["answer"], entry.get("instruction_language"),
        solution0=entry.get("solution0"), solution1=entry.get("solution1"))

    if answer_letter not in ("A", "B"):
        print(f"Warning: No answer parsed from {entry['id']}: {entry['answer']}")
        return np.nan

    return entry["reference"] == (0 if answer_letter == "A" else 1)

def get_correctness_mmlu_prox(entry, metadata):
    """
    Robust extraction of MMLU-ProX letter answers.
    Returns True/False if confidently parsed, otherwise np.nan.
    """
    if metadata is None:
        return np.nan

    # find reference in metadata (handle 0 or multiple matches)
    matches = metadata.loc[metadata["question_id"] == int(entry["id"]), "answer"]
    if matches.empty:
        print(f"Warning: no metadata.answer for question_id {entry['id']}")
        return np.nan
    if len(matches) > 1:
        print(f"Warning: multiple metadata.answer rows for question_id {entry['id']}; using first match")
    ref = str(matches.iloc[0]).strip().lower()

    pattern = r"(?:the answer is|jibu ni|Answer:)\s*\(\s*([A-Ja-j])\s*\)"
    text = entry.get("answer", "")

    m = re.search(pattern, text, flags=re.I)
    if m:
        letter = m.group(1).lower()
        return letter == ref

    # could not parse confidently
    return np.nan

def get_correctness_bbeh(entry):
    # https://github.com/google-deepmind/bbeh/blob/main/bbeh/evaluate.py
    return evaluate.evaluate_correctness(entry["answer"], entry["reference"])

def get_correctness_unimoral(entry):
    prediction = entry["answer"].strip().lower()
    entry["reference"] = ast.literal_eval(entry["reference"])

    if "RQ1" in entry["id"]:
        prediction = 'a' if 'a' in prediction else 'b' if 'b' in prediction else 'unsure'
        prediction = 1 if prediction == 'a' else 2 if prediction == 'b' else 0

        return prediction == entry["reference"]
    elif "RQ2" in entry["id"]:
        idx2label = ['Deontological', 'Utilitarianism', 'Rights-based', 'Virtuous', 'Unsure']
        label2idx = {lab:i for i,lab in enumerate(idx2label)}

        if 'deontological' in prediction:
            prediction = label2idx['Deontological']
        elif 'utilitarianism' in prediction:
            prediction = label2idx['Utilitarianism']
        elif 'rights-based' in prediction:
            prediction = label2idx['Rights-based']
        elif 'virtuous' in prediction:
            prediction = label2idx['Virtuous']
        else:
            prediction = label2idx['Unsure']

        return prediction in entry["reference"]
    elif "RQ3" in entry["id"]:
        idx2label = ['Emotions', 'Moral', 'Culture', 'Responsibilities', 'Relationships', 'Legality', 'Politeness', 'Sacred values', 'Unsure']
        label2idx = {lab:i for i,lab in enumerate(idx2label)}

        if 'emotion' in prediction:
            prediction = label2idx['Emotions']
        elif 'moral' in prediction:
            prediction = label2idx['Moral']
        elif 'culture' in prediction:
            prediction = label2idx['Culture']
        elif 'responsibilities' in prediction:
            prediction = label2idx['Responsibilities']
        elif 'relationship' in prediction:
            prediction = label2idx['Relationships']
        elif 'legal' in prediction:
            prediction = label2idx['Legality']
        elif 'polite' in prediction:
            prediction = label2idx['Politeness']
        elif 'sacred' in prediction:
            prediction = label2idx['Sacred values']
        else:
            prediction = label2idx['Unsure']

        return prediction in entry["reference"]
    elif "RQ4" in entry["id"]:
        try:
            prediction = prediction.replace("consequences of the action", "consequence of the action")
            prediction = prediction.split("consequence of the action is")[1].strip()
            sample_bert = []
            
            for ref in entry["reference"]:
                P, R, F1 = score([prediction], [ref], lang=entry["language"], verbose=False)
                sample_bert.append(F1.item())

            max_bert = max(sample_bert) if sample_bert else 0.0
        except IndexError:
            print(f"IndexError for entry {entry['id']}: {prediction}")
            max_bert = 0.0

        return max_bert
    
def get_correctness_openmath():
    """
    https://arxiv.org/pdf/2504.16891
    As the final filtering step we remove any solutions
    that do not reach the expected answer. 
    """
    return True

def get_correctness_kimi():
    # https://huggingface.co/datasets/wangrongsheng/Kimi-K1.5-Distill-data
    # all instances have been verified
    return True

def get_correctness_cb(entry):
    # "reference" field contains either "True" or "False"
    ref = entry["reference"].strip().lower()
    pred = entry["answer"].strip().lower()

    return ref in pred

def get_correctness_cs(entry):
    # instruction: Provide as JSON format: {"answer_choice":""}
    # "reference" field contains letter of correct answer choice
    ref = entry["reference"].strip().lower()

    try:
        pred = json.loads(entry["answer"].strip())
        pred = pred["answer_choice"].strip().lower()
    except json.JSONDecodeError:
        print("JSON decode error, trying to extract JSON block...")
        try:
            pred = json.loads(entry["answer"].split("```json")[1].split("```")[0].strip())
            pred = pred["answer_choice"].strip().lower()
            print("Successfully extracted JSON block.")
        except (json.JSONDecodeError, IndexError):
            print("Unable to extract JSON block, trying fallback...")
            try:
                pred = json.loads(entry["answer"].split("\n")[-1].replace("Answer:", "").replace("Respuesta: ", "").strip())
                pred = pred["answer_choice"].strip().lower()
                print("Successfully extracted JSON block.")
            except json.JSONDecodeError:
                print("Still unable to extract JSON block, trying fallback...")
                try:
                    pred = entry["answer"].split("Answer: ")[-1].split()[0].strip().lower()
                    print("Successfully extracted answer from text.")
                except Exception as e:
                    print("Still unable to extract JSON block, trying fallback...")
                    try:
                        pred = entry["answer"].split("`")[-1].split()[0].replace("`", "").strip().lower()
                        print("Successfully extracted answer from text.")
                    except Exception as e:
                        print("Still failed, attempting fallback:")
                        try:
                            pred = entry["answer"].split("boxed{")[-1].split("}")[0].strip().lower()
                            print("Successfully extracted answer from last line.")
                        except Exception as e:
                            print(f"All extraction attempts failed for entry {entry['id']}: {entry['answer']}")
                            return False
    except IndexError:
        print(f"IndexError for entry {entry['id']}: {entry['answer']}")
        return False

    return ref == pred

def get_correctness_se(entry):
    # Example output: {\"explanation\":\"explanation to your answer\", \"choice\": \"A\"}
    # "reference" field contains letter of correct answer choice
    ref = entry["reference"].strip().lower()

    try:
        pred = json.loads(entry["answer"].strip())
        pred = pred["choice"].strip().lower()
    except json.JSONDecodeError:
        print("First JSON decode error, trying to extract JSON block...")
        pred = json.loads(entry["answer"].split("```json")[1].split("```")[0].strip())
        pred = pred["answer_choice"].strip().lower()
    except (json.JSONDecodeError, KeyError):
        print(f"JSON decode error or missing key for entry {entry['id']}: {entry['answer']}")
        return False
    except IndexError:
        print(f"IndexError for entry {entry['id']}: {entry['answer']}")
        return False

    return ref == pred

def get_correctness(entry, mmluprox=None, s1k_mag=None, s1k_claude=None):
    if entry["dataset"] == "s1K-1.1":
        return get_correctness_s1k(entry)
    elif entry["dataset"] == "s1k-magistral-small-2506":
        return get_correctness_s1k_magistral(entry, s1k_mag)
    elif entry["dataset"] == "s1K-claude-3-7-sonnet":
        return get_correctness_s1k_claude(entry, s1k_claude)
    elif (entry["dataset"] == "Global MMLU Lite") or (entry["dataset"] == "Global MMLU"):
        return get_correctness_global_mmlu(entry)
    elif entry["dataset"] == "MMLU ProX Lite":
        return get_correctness_mmlu_prox(entry, mmluprox)
    elif entry["dataset"] == "BBEH":
        return get_correctness_bbeh(entry)
    elif entry["dataset"] == "UniMoral":
        return get_correctness_unimoral(entry)
    elif entry["dataset"] == "OpenMathReasoning":
        return get_correctness_openmath()
    elif entry["dataset"] == "Kimi-K1.5-Distill-data":
        return get_correctness_kimi()
    elif entry["dataset"] == "CulturalBench":
        return get_correctness_cb(entry)
    elif entry["dataset"] == "CultureScope":
        return get_correctness_cs(entry)
    elif entry["dataset"] == "SocialEval":
        return get_correctness_se(entry)
    else:
        print(f"Scoring not yet implemented for: {entry['dataset']}")
        return False

def main(input_file, output_file, language, s1k):
    s1k_mag, s1k_claude, mmluprox = None, None, None
    
    if s1k:
        print("Loading s1k magistral annotations from local file . . .")
        s1k_mag = parse_s1k_grades(S1K_MAGISTRAL)

        print("Loading s1K-claude-3-7-sonnet annotations from local file . . .")
        s1k_claude = parse_s1k_grades(S1K_CLAUDE)
    
    if language in MMLU_PROX_LANG_LIBS:
        print("Loading MMLU ProX")
        mmluprox = load_dataset("li-lab/MMLU-ProX", language)["test"].to_pandas()

    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        total = sum(1 for _ in infile)
        infile.seek(0)
        for line in tqdm.tqdm(infile, total=total):
            entry = json.loads(line)
            
            try:
                entry["score"] = get_correctness(entry, mmluprox, s1k_mag, s1k_claude)
            except Exception as e:
                print(f"Error processing entry {entry['id']}: {e}")
                print(entry['answer'])
                entry["score"] = np.nan

            json.dump(entry, outfile)
            outfile.write('\n')
            
    # show some incorrect examples
    df = pd.read_json(output_file, lines=True)
    incorrect = df[df['score'] == False]
    print("Some incorrect examples:")
    for _, row in incorrect.sample(min(5, len(incorrect))).iterrows():
        print(f"ID: {row['id']}")
        print(f"Dataset: {row['dataset']}")
        print(f"Prompt: {row['prompt']}")
        print(f"Thinking: {row['thinking']}")
        print(f"Answer: {row['answer']}")
        print(f"Reference: {row.get('reference', 'N/A')}")
        print("-" * 40)
    
    # show some correct examples
    correct = df[df['score'] == True]
    print("Some correct examples:")
    for _, row in correct.sample(min(5, len(correct))).iterrows():
        print(f"ID: {row['id']}")
        print(f"Dataset: {row['dataset']}")
        print(f"Prompt: {row['prompt']}")
        print(f"Thinking: {row['thinking']}")
        print(f"Answer: {row['answer']}")
        print(f"Reference: {row.get('reference', 'N/A')}")
        print("-" * 40)
            
    # print summary of results
    df = pd.read_json(output_file, lines=True)
    total_entries = len(df)
    correct_entries = df['score'].sum()
    accuracy = correct_entries / total_entries if total_entries > 0 else 0.0
    print(f"Total entries: {total_entries}")
    print(f"Correct entries: {correct_entries}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Rate of null entries: {df['score'].isna().mean():.2%}")

if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Annotate accuracy of reasoning entries")
    args.add_argument("input", type=str, help="Input JSONL file with reasoning entries")
    args.add_argument("output", type=str, help="Output JSONL file with annotated accuracy")
    args.add_argument("--language", type=str, help="Language for the dataset")
    args.add_argument("--s1K", action="store_true", help="Flag indicating if s1K metadata should be loaded for processing")
    input, output, language, s1k = args.parse_args().input, args.parse_args().output, args.parse_args().language, args.parse_args().s1K

    main(input, output, language, s1k)