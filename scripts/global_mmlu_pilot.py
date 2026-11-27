import argparse
import sys
from datasets import load_dataset
import json
import openai
from openai import OpenAI
import os
import pandas as pd
import tqdm

API_KEY = os.getenv("OPENAI_API_KEY")

PROMPTS = "data/global_mmlu_lite/MMLU subject translations - all.csv"
PREFIXES = "data/global_mmlu_lite/mmlu_prompt_prefixes_translated.csv"
POSTFIX_TEMPLATES = {"am": "እባኮትን ደረጃ በደረጃ ያስቡ እና የመጨረሻ መልስዎን \\boxed{} ውስጥ ያስገቡ።",
                         "ar": "يرجى التفكير خطوة بخطوة، ووضع إجابتك النهائية داخل \\boxed{}.",
                         "bn": "অনুগ্রহ করে ধাপে ধাপে যুক্তি দিন, এবং আপনার চূড়ান্ত উত্তর \\boxed{} এর মধ্যে লিখুন।",
                         "cs": "Prosím, zdůvodněte to krok za krokem a konečnou odpověď uveďte do rámečku \\boxed{}.",
                         "de": "Bitte argumentieren Sie Schritt für Schritt und geben Sie Ihre endgültige Antwort in \\boxed{} ein.",
                         "el": "Παρακαλώ συλλογιστείτε βήμα προς βήμα και τοποθετήστε την τελική σας απάντηση εντός \\boxed{}.",
                         "en": "Please reason step by step, and put your final answer within \\boxed{}.",
                         "es": "Por favor, razona paso a paso y coloca tu respuesta final dentro de \\boxed{}.",
                         "fa": "لطفاً گام به گام استدلال کنید و پاسخ نهایی خود را در \\boxed{} قرار دهید.",
                         "fil": "Mangyaring mangatuwiran nang sunud-sunod, at ilagay ang iyong huling sagot sa loob ng \\boxed{}.",
                         "fr": "Veuillez raisonner étape par étape et mettre votre réponse finale dans \\boxed{}.",
                         "ha": "Da fatan za a yi tunani mataki-mataki, kuma sanya amsarku ta ƙarshe a cikin \\ boxed{}.",
                         "he": "אנא נמק שלב אחר שלב, וסמן את תשובתך הסופית בתוך \\מסגרת{}.",
                         "hi": "कृपया चरण दर चरण तर्क दें, और अपना अंतिम उत्तर \\boxed{} में लिखें।",
                         "id": "Silakan pikirkan langkah demi langkah, dan letakkan jawaban akhir Anda di dalam \\boxed{}.",
                         "ig": "Biko tụgharịa uche na ya otu otu, wee tinye azịza ikpeazụ gị n'ime \\boxed{}.",
                         "it": "Ragiona passo per passo e inserisci la risposta finale all'interno di \\boxed{}.",
                         "ja": "段階的に推論し、最終的な答えを \\boxed{} 内に記入してください。",
                         "ko": "단계별로 추론해 주시고, 최종 답변을 \\boxed{} 안에 적어주세요.",
                         "my": "ကျေးဇူးပြု၍ တစ်ဆင့်ပြီးတစ်ဆင့် အကြောင်းပြချက်ပေးပြီး သင်၏နောက်ဆုံးအဖြေကို \\boxed{} အတွင်း ထည့်ပါ။",
                         "ms": "Sila berikan alasan langkah demi langkah, dan letakkan jawapan akhir anda dalam \\boxed{}.",
                         "ne": "कृपया चरणबद्ध रूपमा तर्क गर्नुहोस्, र आफ्नो अन्तिम उत्तर \\boxed{} भित्र राख्नुहोस्।",
                         "pt": "Por favor, raciocine passo a passo e coloque a sua resposta final dentro de \\boxed{}.",
                         "ru": "Пожалуйста, рассуждайте пошагово и поместите свой окончательный ответ в \\boxed{}.",
                         "sw": "Tafadhali sababu hatua kwa hatua, na uweke jibu lako la mwisho ndani ya \\boxed{}.",
                         "te": "దయచేసి దశలవారీగా తర్కించండి మరియు మీ తుది సమాధానాన్ని \\బాక్స్డ్{}లో ఉంచండి.",
                         "vi": "Vui lòng lý giải từng bước và đưa câu trả lời cuối cùng vào trong \\boxed{}.",
                         "yo": "Jọwọ ronu ni igbese nipa igbese, ki o si fi idahun ikẹhin rẹ si inu \\boxed{}.",
                         "zh": "请通过逐步推理来解答问题，并把最终答案放置于\\boxed{}中。",}

client = None

def get_client():
    """Returns the DeepSeek API client, creating it on first use. The key is only needed here,
    so the prompt helpers in this module can be imported without it."""
    global client
    if client is None:
        api_key = API_KEY or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("No API key found. Please set the OPENAI_API_KEY environment variable.")
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return client

def get_response(message):
    messages = [{"role": "user", "content": message}]
    response = get_client().chat.completions.create(
        model="deepseek-reasoner",
        messages=messages
    )

    return response

def save_response(response, fp):
    reasoning_content = response.choices[0].message.reasoning_content
    content = response.choices[0].message.content

    with open(fp, "w") as f:
        json.dump({"content": content, "reasoning_content": reasoning_content}, f)

def save_prompt(prompt, fp):
    with open(fp, "w") as f:
        f.write(prompt)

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

def construct_prompt(example, language, prefixes_df):
    """
    https://arxiv.org/pdf/2009.03300
    We begin each
    prompt with “The following are multiple choice
    questions (with answers) about [subject].” For
    zero-shot evaluation, we append the question to
    the prompt. For few-shot evaluation, we add up
    to 5 demonstration examples with answers to
    the prompt before appending the question. All
    prompts end with “Answer: ”. 

    types of Chinese multiple choice questions: 
    https://zh.wikipedia.org/zh-cn/%E9%81%B8%E6%93%87%E9%A1%8C#%E5%8D%95%E9%A1%B9%E9%80%89%E6%8B%A9%E9%A2%98
    """
    if example["question"] is None:
        example["prompt"] = ""

        return example

    prompt = ""

    try:
        prefix = prefixes_df.loc[prefixes_df["en_sub"] == example["subject"], language].item()
    except ValueError:
        print(f"Subject {example['subject']} not found in prefixes_df", file=sys.stderr)
        print(prefixes_df.loc[prefixes_df["en_sub"].replace(" ", "_").str.lower() == example["subject"], language])
        sys.exit(1)
        
    prompt += prefix + "\n"
    
    prompt += example["question"] + "\n"

    prompt += "(A) " + example["option_a"] + "\n"
    prompt += "(B) " + example["option_b"] + "\n"
    prompt += "(C) " + example["option_c"] + "\n"
    prompt += "(D) " + example["option_d"] + "\n"

    prompt += POSTFIX_TEMPLATES[language] + "\n"

    example["prompt"] = prompt

    return example

def main(languages, output_dir):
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
        splits_by_lang[language]["test"] = splits_by_lang[language]["test"].map(construct_prompt, 
                                                                                fn_kwargs={"language": language,
                                                                                           "subjects": subjects})

        for ex in tqdm.tqdm(splits_by_lang[language]["test"]):
            
            file_prefix = os.path.join(output_dir, language, os.path.dirname(ex['sample_id']))

            if not os.path.exists(file_prefix):
                os.makedirs(file_prefix)

            # check if the file already exists
            # if it does, skip the example
            # if not, save the prompt and get the response
            # and save the response
            if not os.path.exists(f"{output_dir}/{language}/{ex['sample_id']}.txt"):
                try:
                    save_prompt(ex["prompt"], f"{output_dir}/{language}/{ex['sample_id']}.txt")
                except Exception as e:
                    print(f"Failed to save prompt for {ex['sample_id']}: {e}")

            if not os.path.exists(f"{output_dir}/{language}/{ex['sample_id']}.json"):
                try:
                    response = get_response(ex["prompt"])
                except openai.InternalServerError as e:
                    print(f"Internal server error for {ex['sample_id']}: {e}")
                    print("Prompt: {}".format(ex["prompt"]))
                    continue
                except json.JSONDecodeError as e:
                    print(f"JSON decode error for {ex['sample_id']}: {e}")
                    print("Prompt: {}".format(ex["prompt"]))
                    continue

                try:
                    save_response(response, f"{output_dir}/{language}/{ex['sample_id']}.json")
                except Exception as e:
                    print(f"Failed to save response for {ex['sample_id']}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Global MMLU Pilot")
    # add argument that takes list of language splits to process
    parser.add_argument("--languages", nargs="+", help="List of language splits to process, e.g. --languages en zh")
    parser.add_argument("--output_dir", type=str, help="Output directory to save prompts and responses")
    args = parser.parse_args()

    main(args.languages, args.output_dir)

