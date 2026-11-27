# Usage: python evaluate_mmlu_prox_lite.py --model <model> --outdir <output_directory> --languages <language1> <language2> ... --tgt_lang <target_language> --lda_model_path <path_to_lda_model> --langvec_path <path_to_langvec> --batch_size <batch_size> --direct --debug --temperature <temperature> --top_p <top_p> --top_k <top_k> --max_tokens <max_tokens>
import argparse
from datasets import load_dataset
import json
import os
import torch
import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

CACHE_DIR = os.path.expandvars("${HF_HOME}")  # Set your Hugging Face home directory

# https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B?chat_template=default&format=true
DEFAULT_CHAT = """{%- if not add_generation_prompt is defined -%}
	{%- set add_generation_prompt = false -%}
{%- endif -%}
{%- set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt="") -%}
{%- for message in messages -%}
	{%- if message["role"] == "system" -%}
		{%- set ns.system_prompt = message["content"] -%}
	{%- endif -%}
{%- endfor -%}
{{- bos_token -}}
{{- ns.system_prompt -}}
{%- for message in messages -%}
	{%- if message["role"] == "user" -%}
		{%- set ns.is_tool = false -%}
		{{- "<｜User｜>" + message["content"] -}}
	{%- endif -%}
	{%- if message["role"] == "assistant" and message["content"] is none -%}
		{%- set ns.is_tool = false -%}
		{%- for tool in message["tool_calls"] -%}
			{%- if not ns.is_first -%}
				{{- "<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>" + tool["type"] + "<｜tool▁sep｜>" + tool["function"]["name"] + "\n" + "```json" + "\n" + tool["function"]["arguments"] + "\n" + "```" + "<｜tool▁call▁end｜>" -}}
				{%- set ns.is_first = true -%}
			{%- else -%}
				{{- "\n" + "<｜tool▁call▁begin｜>" + tool["type"] + "<｜tool▁sep｜>" + tool["function"]["name"] + "\n" + "```json" + "\n" + tool["function"]["arguments"] + "\n" + "```" + "<｜tool▁call▁end｜>" -}}
				{{- "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>" -}}
			{%- endif -%}
		{%- endfor -%}
	{%- endif -%}
	{%- if message["role"] == "assistant" and message["content"] is not none -%}
		{%- if ns.is_tool -%}
			{{- "<｜tool▁outputs▁end｜>" + message["content"] + "<｜end▁of▁sentence｜>" -}}
			{%- set ns.is_tool = false -%}
		{%- else -%}
			{%- set content = message["content"] -%}
			{%- if "</think>" in content -%}
				{%- set content = content.split("</think>")[-1] -%}
			{%- endif -%}
			{{- "<｜Assistant｜>" + content + "<｜end▁of▁sentence｜>" -}}
		{%- endif -%}
	{%- endif -%}
	{%- if message["role"] == "tool" -%}
		{%- set ns.is_tool = true -%}
		{%- if ns.is_output_first -%}
			{{- "<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>" + message["content"] + "<｜tool▁output▁end｜>" -}}
			{%- set ns.is_output_first = false -%}
		{%- else -%}
			{{- "\n<｜tool▁output▁begin｜>" + message["content"] + "<｜tool▁output▁end｜>" -}}
		{%- endif -%}
	{%- endif -%}
{%- endfor -%}
{%- if ns.is_tool -%}
	{{- "<｜tool▁outputs▁end｜>" -}}
{%- endif -%}
{%- if add_generation_prompt and not ns.is_tool -%}
	{{- "<｜Assistant｜><think>\n" -}}
{%- endif -%}"""
DIRECT_CHAT = """{%- if not add_generation_prompt is defined -%}
	{%- set add_generation_prompt = false -%}
{%- endif -%}
{%- set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt="") -%}
{%- for message in messages -%}
	{%- if message["role"] == "system" -%}
		{%- set ns.system_prompt = message["content"] -%}
	{%- endif -%}
{%- endfor -%}
{{- bos_token -}}
{{- ns.system_prompt -}}
{%- for message in messages -%}
	{%- if message["role"] == "user" -%}
		{%- set ns.is_tool = false -%}
		{{- "<｜User｜>" + message["content"] -}}
	{%- endif -%}
	{%- if message["role"] == "assistant" and message["content"] is none -%}
		{%- set ns.is_tool = false -%}
		{%- for tool in message["tool_calls"] -%}
			{%- if not ns.is_first -%}
				{{- "<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>" + tool["type"] + "<｜tool▁sep｜>" + tool["function"]["name"] + "\n" + "```json" + "\n" + tool["function"]["arguments"] + "\n" + "```" + "<｜tool▁call▁end｜>" -}}
				{%- set ns.is_first = true -%}
			{%- else -%}
				{{- "\n" + "<｜tool▁call▁begin｜>" + tool["type"] + "<｜tool▁sep｜>" + tool["function"]["name"] + "\n" + "```json" + "\n" + tool["function"]["arguments"] + "\n" + "```" + "<｜tool▁call▁end｜>" -}}
				{{- "<｜tool▁calls▁end｜><｜end▁of▁sentence｜>" -}}
			{%- endif -%}
		{%- endfor -%}
	{%- endif -%}
	{%- if message["role"] == "assistant" and message["content"] is not none -%}
		{%- if ns.is_tool -%}
			{{- "<｜tool▁outputs▁end｜>" + message["content"] + "<｜end▁of▁sentence｜>" -}}
			{%- set ns.is_tool = false -%}
		{%- else -%}
			{%- set content = message["content"] -%}
			{{- "<｜Assistant｜>" + content -}}
		{%- endif -%}
	{%- endif -%}
	{%- if message["role"] == "tool" -%}
		{%- set ns.is_tool = true -%}
		{%- if ns.is_output_first -%}
			{{- "<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>" + message["content"] + "<｜tool▁output▁end｜>" -}}
			{%- set ns.is_output_first = false -%}
		{%- else -%}
			{{- "\n<｜tool▁output▁begin｜>" + message["content"] + "<｜tool▁output▁end｜>" -}}
		{%- endif -%}
	{%- endif -%}
{%- endfor -%}
{%- if ns.is_tool -%}
	{{- "<｜tool▁outputs▁end｜>" -}}
{%- endif -%}"""

# You can see here that the MMLU_ProX creators use temperature = 0 and max_gen_toks = 2048 in their original evaluation: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/mmlu_prox/en/_en_template_yaml
# vllm docs: temperature = "zero means greedy sampling."
# See transformers docs: https://huggingface.co/docs/transformers/en/main_classes/text_generation
TEMPERATURE = 0
MAX_TOKENS = 32768 # 2048 is the lm-evaluation-harness default

# Fillers for prompt template can be found at https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/mmlu_prox/lang_libs.py
# They are copy-pasted from there below
choices = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
]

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

LANG_SUBJECTS = {
    "en": {
        "biology": "biology",
        "business": "business",
        "chemistry": "chemistry",
        "computer_science": "computer_science",
        "economics": "economics",
        "engineering": "engineering",
        "health": "health",
        "history": "history",
        "law": "law",
        "math": "math",
        "other": "other",
        "philosophy": "philosophy",
        "physics": "physics",
        "psychology": "psychology",
    },
    "ja": {
        "biology": "生物学",
        "business": "ビジネス",
        "chemistry": "化学",
        "computer_science": "コンピュータサイエンス",
        "economics": "経済学",
        "engineering": "工学",
        "health": "健康科学",
        "history": "歴史",
        "law": "法律",
        "math": "数学",
        "other": "その他",
        "philosophy": "哲学",
        "physics": "物理学",
        "psychology": "心理学",
    },
    "zh": {
        "biology": "生物学",
        "business": "商业",
        "chemistry": "化学",
        "computer_science": "计算机科学",
        "economics": "经济学",
        "engineering": "工程学",
        "health": "健康",
        "history": "历史",
        "law": "法律",
        "math": "数学",
        "other": "其他",
        "philosophy": "哲学",
        "physics": "物理学",
        "psychology": "心理学",
    },
    "ko": {
        "biology": "생물학",
        "business": "경영학",
        "chemistry": "화학",
        "computer_science": "컴퓨터 과학",
        "economics": "경제학",
        "engineering": "공학",
        "health": "건강",
        "history": "역사",
        "law": "법률",
        "math": "수학",
        "other": "기타",
        "philosophy": "철학",
        "physics": "물리학",
        "psychology": "심리학",
    },
    "fr": {
        "biology": "biologie",
        "business": "commerce",
        "chemistry": "chimie",
        "computer_science": "informatique",
        "economics": "économie",
        "engineering": "ingénierie",
        "health": "santé",
        "history": "histoire",
        "law": "droit",
        "math": "mathématiques",
        "other": "autre",
        "philosophy": "philosophie",
        "physics": "physique",
        "psychology": "psychologie",
    },
    "de": {
        "biology": "Biologie",
        "business": "Wirtschaft",
        "chemistry": "Chemie",
        "computer_science": "Informatik",
        "economics": "Ökonomie",
        "engineering": "Ingenieurwesen",
        "health": "Gesundheit",
        "history": "Geschichte",
        "law": "Recht",
        "math": "Mathematik",
        "other": "Sonstiges",
        "philosophy": "Philosophie",
        "physics": "Physik",
        "psychology": "Psychologie",
    },
    "es": {
        "biology": "biología",
        "business": "negocios",
        "chemistry": "química",
        "computer_science": "informática",
        "economics": "economía",
        "engineering": "ingeniería",
        "health": "salud",
        "history": "historia",
        "law": "derecho",
        "math": "matemáticas",
        "other": "otro",
        "philosophy": "filosofía",
        "physics": "física",
        "psychology": "psicología",
    },
    "pt": {
        "biology": "biologia",
        "business": "negócios",
        "chemistry": "química",
        "computer_science": "ciência da computação",
        "economics": "economia",
        "engineering": "engenharia",
        "health": "saúde",
        "history": "história",
        "law": "direito",
        "math": "matemática",
        "other": "outro",
        "philosophy": "filosofia",
        "physics": "física",
        "psychology": "psicologia",
    },
    "sw": {
        "biology": "biolojia",
        "business": "biashara",
        "chemistry": "kemia",
        "computer_science": "sayansi ya kompyuta",
        "economics": "uchumi",
        "engineering": "uhandisi",
        "health": "afya",
        "history": "historia",
        "law": "sheria",
        "math": "hisabati",
        "other": "nyingine",
        "philosophy": "falsafa",
        "physics": "fizikia",
        "psychology": "saikolojia",
    },
    "th": {
        "biology": "ชีววิทยา",
        "business": "ธุรกิจ",
        "chemistry": "เคมี",
        "computer_science": "วิทยาการคอมพิวเตอร์",
        "economics": "เศรษฐศาสตร์",
        "engineering": "วิศวกรรมศาสตร์",
        "health": "สุขภาพ",
        "history": "ประวัติศาสตร์",
        "law": "กฎหมาย",
        "math": "คณิตศาสตร์",
        "other": "อื่นๆ",
        "philosophy": "ปรัชญา",
        "physics": "ฟิสิกส์",
        "psychology": "จิตวิทยา",
    },
    "ar": {
        "biology": "علم الأحياء",
        "business": "الأعمال",
        "chemistry": "الكيمياء",
        "computer_science": "علوم الكمبيوتر",
        "economics": "الاقتصاد",
        "engineering": "الهندسة",
        "health": "الصحة",
        "history": "التاريخ",
        "law": "القانون",
        "math": "الرياضيات",
        "other": "أخرى",
        "philosophy": "الفلسفة",
        "physics": "الفيزياء",
        "psychology": "علم النفس",
    },
    "hi": {
        "biology": "जीव विज्ञान",
        "business": "व्यापार",
        "chemistry": "रसायन विज्ञान",
        "computer_science": "कंप्यूटर विज्ञान",
        "economics": "अर्थशास्त्र",
        "engineering": "इंजीनियरिंग",
        "health": "स्वास्थ्य",
        "history": "इतिहास",
        "law": "कानून",
        "math": "गणित",
        "other": "अन्य",
        "philosophy": "दर्शनशास्त्र",
        "physics": "भौतिकी",
        "psychology": "मनोविज्ञान",
    },
    "bn": {
        "biology": "জীববিজ্ঞান",
        "business": "ব্যবসা",
        "chemistry": "রসায়ন",
        "computer_science": "কম্পিউটার বিজ্ঞান",
        "economics": "অর্থনীতি",
        "engineering": "প্রকৌশল",
        "health": "স্বাস্থ্য",
        "history": "ইতিহাস",
        "law": "আইন",
        "math": "গণিত",
        "other": "অন্যান্য",
        "philosophy": "দর্শন",
        "physics": "পদার্থবিজ্ঞান",
        "psychology": "মনোবিজ্ঞান",
    },
}

NO_THINK = {"en": "Okay, I have finished thinking.",
            "ja": "はい、考え終わりました。",
            "zh": "好的，我想完了。",
            "ko": "좋아요, 생각은 끝났어요.",
            "fr": "Ok, j'ai fini de réfléchir.",
            "de": "Okay, ich bin fertig mit Nachdenken.",
            "es": "Bueno, ya terminé de pensar.",
            "pt": "Ok, já acabei de pensar.",
            "sw": "Sawa, nimemaliza kufikiria.",
            "th": "โอเค ฉันคิดเสร็จแล้ว",
            "ar": "حسنًا، لقد انتهيت من التفكير.",
            "hi": "ठीक है, मैंने सोचना समाप्त कर दिया है।",
            "bn": "ঠিক আছে, আমি ভাবনা শেষ করেছি।",
            }

def make_prompt(example, language, tgt_lang=""):
    # Question introduction ("The following are multiple choice . . .")
    if tgt_lang != "":
        prompt = LANG_LIBS[tgt_lang][3].format(subject=LANG_SUBJECTS[tgt_lang][example["category"].replace(" ", "_")],
                                               ans_suffix=LANG_LIBS[tgt_lang][5].format("X"))
    else:
        prompt = LANG_LIBS[language][3].format(subject=LANG_SUBJECTS[language][example["category"].replace(" ", "_")],
                                            ans_suffix=LANG_LIBS[language][5].format("X"))
    prompt += "\n"

    # "Question:" prefix
    prompt += LANG_LIBS[language][0]
    prompt += "\n"

    # Question text
    prompt += example["question"]
    prompt += "\n"
    prompt += LANG_LIBS[language][1]
    prompt += "\n"
    for i in range(10):
        if example["option_{}".format(i)] is not None:
            prompt += "({})".format(choices[i]) + ". " + example["option_{}".format(i)]
            prompt += "\n"

    # "Answer: Let's think step by step."
    if tgt_lang != "":
        prompt += LANG_LIBS[tgt_lang][2]
    else:
        prompt += LANG_LIBS[language][2]
    prompt += " "

    # "Reply in English."
    if tgt_lang != "":
        prompt += LANG_LIBS[tgt_lang][6]

    example["prompt"] = prompt

    return example

def load_model(model):
    print("Loading model: ", model)
    print("Using the following GPUs: ", os.environ["CUDA_VISIBLE_DEVICES"])
    print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    num_gpus = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))

    # https://docs.vllm.ai/en/latest/api/vllm/config.html#vllm.config.ModelConfig.max_model_len
    return LLM(model=model, download_dir=CACHE_DIR, tensor_parallel_size=num_gpus)

def get_response(model_str, model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens, language=""):
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_deepseek_distill(model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens, language)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_deepseek_distill(model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens, language)
    elif model_str == "google/gemma-3-4b-it":
        return get_response_gemma(model, tokenizer, inputs)
    elif model_str == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1":
        return get_response_nemotron(model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens)
    elif model_str == "Qwen/Qwen3-30B-A3B-Thinking-2507": # formatted like DeepSeek inputs
        return get_response_deepseek_distill(model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens, language)
    else:
        raise ValueError("Model not supported: {}".format(model_str))

def get_response_nemotron_itlc(tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens):
    conversations = []
    prompts = []
    completions = []

    print("Preparing inputs for vLLM")
    print("Direct evaluation:", direct)
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        # system prompt controls whether thinking is on/off
        if direct:
            system_message = {"role": "system", "content": "detailed thinking off"}

            conversation.append(system_message)
        else:
            system_message = {"role": "system", "content": "detailed thinking on"}

            conversation.append(system_message)

        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if direct:
            # https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-8B-v1
            # "For some prompts, even though thinking is disabled, the model emergently 
            # prefers to think before responding. But if desired, the users can prevent 
            # it by pre-filling the assistant response."
            prefill = {"role":"assistant", "content":"<think>\n</think>"}

            conversation.append(prefill)

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

        prompts.append(prompt)

    for i in tqdm.tqdm(range(0, len(prompts), batch_size)):
        completions += itlc.generate(prompt=prompts[i:i+batch_size], 
                                    src_id=evaluate_crosslingual_control.LANG_CODE[evaluate_crosslingual_control.ISO_CONV[src]],
                                    tgt_id=evaluate_crosslingual_control.LANG_CODE[evaluate_crosslingual_control.ISO_CONV[tgt]], 
                                    max_new_tokens=max_tokens,
                                    task="monolingual" if src == tgt else "crosslingual",
                                    top_p=top_p,
                                    temperature=temperature,
                                    top_k=top_k,)

    return (prompts, completions)

def get_response_nemotron(model, tokenizer, inputs, direct, max_tokens, temperature=1, top_p=1, top_k=-1):
    # use vllm defaults: https://docs.vllm.ai/en/v0.6.4/dev/sampling_params.html
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=top_p, top_k=top_k)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    print("Direct evaluation:", direct)
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        # system prompt controls whether thinking is on/off
        if direct:
            system_message = {"role": "system", "content": "detailed thinking off"}

            conversation.append(system_message)
        else:
            system_message = {"role": "system", "content": "detailed thinking on"}

            conversation.append(system_message)

        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if direct:
            # https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-8B-v1
            # "For some prompts, even though thinking is disabled, the model emergently 
            # prefers to think before responding. But if desired, the users can prevent 
            # it by pre-filling the assistant response."
            prefill = {"role":"assistant", "content":"<think>\n</think>"}

            conversation.append(prefill)

        conversations.append(conversation)

        prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)

        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,
    ))

def get_response_itlc(model_str, tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens):
    if model_str == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
        return get_response_deepseek_distill_itlc(tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens)
    elif model_str == "deepseek-ai/DeepSeek-R1-Distill-Llama-8B":
        return get_response_deepseek_distill_itlc(tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens)
    elif model_str == "nvidia/Llama-3.1-Nemotron-Nano-8B-v1":
        return get_response_nemotron_itlc(tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens)
    else:
        raise ValueError("Model not supported: {}".format(model_str))
    
def get_response_deepseek_distill_itlc(tokenizer, inputs, batch_size, itlc, src, tgt, direct, temperature, top_p, top_k, max_tokens):
    conversations = []
    prompts = []

    print("Preparing inputs for ITLC")
    print("Direct evaluation:", direct)
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if direct:
            assistant_message = {"role": "assistant", "content": "<think>\n" + NO_THINK[tgt] + "\n</think>"}

            conversation.append(assistant_message)

        conversations.append(conversation)

        if not direct:
            prompt = tokenizer.apply_chat_template(
                            conversation,
                            tokenize=False,)
        else:
            prompt = tokenizer.apply_chat_template(
                            conversation,
                            tokenize=False,
                            chat_template=DIRECT_CHAT,)
        
        prompts.append(prompt)

    completions = []
    print("Direct evaluation:", direct)
    for i in tqdm.tqdm(range(0, len(prompts), batch_size)):
        completions += itlc.generate(prompt=prompts[i:i+batch_size], 
                                    src_id=evaluate_crosslingual_control.LANG_CODE[evaluate_crosslingual_control.ISO_CONV[src]],
                                    tgt_id=evaluate_crosslingual_control.LANG_CODE[evaluate_crosslingual_control.ISO_CONV[tgt]], 
                                    max_new_tokens=max_tokens,
                                    task="monolingual" if src == tgt else "crosslingual",
                                    top_p=top_p,
                                    temperature=temperature,
                                    top_k=top_k,)
            
    return (prompts, completions)

def get_response_deepseek_distill(model, tokenizer, inputs, direct, temperature, top_p, top_k, max_tokens, language=""):
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=top_p, top_k=top_k)

    conversations = []
    prompts = []

    print("Preparing inputs for vLLM")
    print("Direct evaluation:", direct)
    for input in tqdm.tqdm(inputs):
        conversation = []
        
        user_message = {"role": "user", "content": input}
        conversation.append(user_message)

        if direct:
            assistant_message = {"role": "assistant", "content": "<think>\n" + NO_THINK[language] + "\n</think>"}

            conversation.append(assistant_message)

        conversations.append(conversation)

        if not direct:
            prompt = tokenizer.apply_chat_template(
                            conversation,
                            tokenize=False,)
        else:
            prompt = tokenizer.apply_chat_template(
                            conversation,
                            tokenize=False,
                            chat_template=DIRECT_CHAT,)
        
        prompts.append(prompt)

    # see here for default chat template: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/blob/main/tokenizer_config.json
    return (prompts, model.chat(
            conversations,
            sampling_params,
            chat_template=DEFAULT_CHAT if not direct else DIRECT_CHAT,
    ))

def get_response_gemma(model, tokenizer, inputs):
    sampling_params = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_TOKENS)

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
                        tokenize=False,)
        
        prompts.append(prompt)

    return (prompts, model.chat(
            conversations,
            sampling_params,
    ))

def main(model_dir, output_dir, languages, temperature, top_p, top_k, max_tokens, debug=False, full=False):
    llm, tokenizer = None, None

    llm = load_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    splits_by_lang = dict()
    for language in languages:
        print("Loading {} subset".format(language))
        
        if not full:
            splits_by_lang[language] = load_dataset("li-lab/MMLU-ProX-Lite", language)
        else:
            splits_by_lang[language] = load_dataset("li-lab/MMLU-ProX", language)
        
        splits_by_lang[language]["test"] = splits_by_lang[language]["test"].map(make_prompt, fn_kwargs={"language": language},)

        input_list = []
        sample_ids = []
        file_prefixes = []

        print("Saving prompts for {} subset".format(language))
        for ex in tqdm.tqdm(splits_by_lang[language]["test"]):
            if ex["prompt"] == "":
                continue

            input_list.append(ex["prompt"])
            sample_ids.append(ex["question_id"])

            file_prefix = os.path.join(output_dir, language)

            if not os.path.exists(file_prefix):
                os.makedirs(file_prefix)

            file_prefixes.append(file_prefix)

            if debug:
                break

        print("Generating responses for {} subset".format(language))
        
        prompts, outputs = [], []
        
        prompts, outputs = get_response(model_dir, llm, tokenizer, input_list, direct=False, language=language, 
                                        temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens)
    
        # save outputs, including prompts
        save_outputs(prompts, outputs, sample_ids, file_prefixes)

def save_outputs(prompts, outputs, sample_ids, output_dir):
    # https://docs.vllm.ai/en/latest/models/generative_models.html?h=llm.chat#llmchat
    for prompt, output, id, path in tqdm.tqdm(zip(prompts, outputs, sample_ids, output_dir), total=len(sample_ids), desc="Saving outputs"):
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
            json.dump({"prompt": prompt, "content": txt}, f, ensure_ascii=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MMLU Prox Lite")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--languages", type=str, nargs="+", default=list(LANG_LIBS.keys()), help="Languages to evaluate (default: all supported languages)")
    parser.add_argument("--debug", action="store_true", help="Debug mode, prints additional information")
    parser.add_argument("--temperature", type=float, default=TEMPERATURE, help="Temperature for sampling (default: 0)")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p for nucleus sampling (default: 0.95)")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k for sampling (default: 50)")
    parser.add_argument("--max_tokens", type=int, default=MAX_TOKENS, help="Maximum number of tokens to generate (default: 32768)")
    parser.add_argument("--full", action="store_true", help="Use full evaluation (default: False, uses Lite subset for faster evaluation)")
    args = parser.parse_args()

    main(model_dir=args.model, output_dir=args.outdir, languages=args.languages, debug=args.debug,
         temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_tokens, full=args.full)