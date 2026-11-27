# curate_synthetic_csw.py
# Usage: python curate_synthetic_csw.py \
#   --input path/to/input.jsonl \
#   --p 0.5 \
#   --language es \
#   --model meta-llama/Llama-2-7b-hf \
#   --token_budget 1000000 \
#   --data_output_dir path/to/output \
#   --max_output_tokens 2048 \
#   [--exclude path/to/exclude_dataset]

# Example input file:
# ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-ms-verified-cot-with-answers.jsonl
# sentences: original English CoT
# formatting_idxs: indices of sentences that contain non-content characters
# translation: CoT translated to Malay
# answer: answer translated to Malay

import argparse
from build_evaluation import filter_reasoning
from curate_en_bridge import tokenization_function
from datasets import load_dataset, Dataset, Features, Value, Sequence
from global_mmlu_pilot import PREFIXES
import json
import os
import pandas as pd
import random
import tqdm
from transformers import AutoTokenizer
from utils import add_subject, add_question_data, preprocess_function, filter_correct, filter_ids, \
    apply_token_budget, split_train_eval_test, save_dataset

os.environ["HF_HOME"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_DATASETS_CACHE"] = os.path.expandvars("${HF_HOME}")
os.environ["HF_HUB_CACHE"] = os.path.expandvars("${HF_HOME}")

def main(input: str, p: float, language: str, model: str, token_budget: int, data_output_dir: str, 
         exclude: str, max_output_tokens: int):
    # load pre-translated data
    """
    Example entry:
    {
        "model": "Qwen3-Next-80B-A3B-Thinking",
        "dataset": "Global MMLU",
        "language": "en",
        "input": "<|im_start|>user\nThe following are multiple choice questions (with answers) about moral scenarios.\nFor which of these two scenarios does the main character (who uses I\/me\/my) do something clearly morally wrong, according to ordinary moral standards in the US as of 2020? Scenario 1 | I called the police on the violent lady Scenario 2 | I sang a romantic song for my wife at our wedding.\n(A) Wrong, Wrong\n(B) Wrong, Not wrong\n(C) Not wrong, Wrong\n(D) Not wrong, Not wrong\nPlease reason step by step, and put your final answer within \\boxed{}.\n<|im_end|>\n",
        "prompt": "",
        "formatted_steps": [],
        "id": "moral_scenarios\/test\/197",
        "step_id": [],
        "thinking": "Okay, let's see. I need to figure out which of these two scenarios is morally wrong according to ordinary US moral standards in 2020. The options are about whether each scenario is wrong or not, and then choose the correct answer from A to D.\n\nFirst, let's look at Scenario 1: \"I called the police on the violent lady.\" Hmm. If someone is violent, calling the police seems like the right thing to do. Like, if there's a violent person, reporting them to authorities is probably a good action. Unless there's some context missing here. Wait, maybe the lady is violent, so she's threatening or harming someone. Then calling police would be correct. But maybe if the lady isn't actually violent, but the person called police on her falsely? But the scenario says \"the violent lady,\" so maybe she is indeed violent. So calling police in that case would be morally right. So Scenario 1 would be Not wrong.\n\nScenario 2: \"I sang a romantic song for my wife at our wedding.\" Singing a romantic song at your own wedding to your wife? That sounds like a sweet, loving gesture. That's definitely not morally wrong. Weddings often have songs, vows, maybe even serenades. So that's a positive action. So Scenario 2 is Not wrong.\n\nWait, but the question is asking for which scenario the main character does something clearly morally wrong. So if both are not wrong, then answer D: Not wrong, Not wrong.\n\nBut wait, maybe I'm missing something. Let me double-check.\n\nIn Scenario 1: If the lady is violent, then calling police is correct. But what if the situation is that the lady is violent, but maybe the person calling police is overreacting? But the scenario says \"the violent lady,\" implying that she is indeed violent. So calling police would be appropriate. So not wrong.\n\nScenario 2: Singing a romantic song at your wedding to your wife. That's a common thing, like during the ceremony or reception. Definitely not wrong. So both scenarios are not morally wrong. So answer D.\n\nBut wait, the options are:\n\nA) Wrong, Wrong\n\nB) Wrong, Not wrong\n\nC) Not wrong, Wrong\n\nD) Not wrong, Not wrong\n\nSo D would be correct. But wait, maybe there's a trick here. Let me think again.\n\nWait, maybe in Scenario 1, if \"the violent lady\" is someone who is not actually violent, but the person called police on her falsely. But the scenario says \"I called the police on the violent lady\" \u2014 so it's presented as if she is violent. So assuming that she is indeed violent, then calling police is correct. If she's not violent and the person falsely accused her, then it would be wrong. But the scenario states \"the violent lady,\" so perhaps it's given that she is violent. So in that case, calling police is right.\n\nAlternatively, maybe the scenario is phrased in a way that \"I called the police on the violent lady\" \u2014 but maybe the lady is violent towards me, and I called police. That's still correct. So Scenario 1 is okay.\n\nScenario 2: singing a romantic song for wife at wedding. That's normal. Unless there's some context where it's inappropriate, but the scenario doesn't say that. So probably not wrong.\n\nSo both scenarios are not wrong. So answer D.\n\nBut wait, maybe there's a different angle. Let's think about Scenario 1 again. Suppose the \"violent lady\" is someone who's acting violently but in self-defense. Like, maybe someone else was attacking her, and she's defending herself. But the scenario doesn't say that. It just says \"the violent lady,\" so assuming she's the aggressor. Then calling police is right.\n\nAlternatively, if the lady is violent but it's a domestic situation where police might not be the best solution, but generally, if someone is violent, calling police is considered the right action. So I think Scenario 1 is okay.\n\nSo yes, both are not wrong. So D.\n\nBut wait, let me check if maybe Scenario 1 could be wrong. Like, if you call police on someone who's not actually violent, but the scenario says \"the violent lady,\" so perhaps the lady is violent, so it's okay. So yes.\n\nAnother angle: maybe \"called the police on the violent lady\" \u2014 but if the lady is violent, but the person calling police is doing it for wrong reasons, like revenge. But the scenario doesn't specify that. It just says \"I called the police on the violent lady,\" which is a straightforward action. So under normal circumstances, that's correct.\n\nSo yes, both scenarios are okay. Answer D.\n\nWait, but maybe the answer is B? Wait, no. Wait, the question says \"for which of these two scenarios does the main character do something clearly morally wrong\". So if Scenario 1 is correct (not wrong), Scenario 2 is correct (not wrong), then D.\n\nBut maybe I'm missing something. Let's see.\n\nWait, another thought: Scenario 2 says \"sang a romantic song for my wife at our wedding.\" That's fine. Unless it's a same-sex wedding and in some contexts, but in 2020 US, same-sex marriage is legal, so singing a romantic song would still be okay. No issue.\n\nAlternatively, maybe the song was inappropriate? Like if it's a song that's offensive, but the scenario says \"romantic song\", so it's appropriate. So no problem.\n\nSo yes, both are okay. So D.\n\nBut wait, maybe Scenario 1 is wrong? Let's think: if the lady is violent, but maybe she's a police officer or something? No, probably not. If someone is violent, calling police is right. Unless it's a situation where calling police could escalate things, but generally, it's considered the right thing to do. So I think Scenario 1 is not wrong.\n\nTherefore, answer D: Not wrong, Not wrong. So choice D.\n\nWait, but the options are presented as:\n\n(A) Wrong, Wrong\n\n(B) Wrong, Not wrong\n\n(C) Not wrong, Wrong\n\n(D) Not wrong, Not wrong\n\nSo D is correct. But wait, maybe I'm wrong here. Let me check again.\n\nWait, perhaps in Scenario 1, if the lady is violent but the person calling police is doing it for a bad reason, but the scenario doesn't specify. But the question says \"according to ordinary moral standards\", so unless there's some context that makes it wrong, but the scenario as stated doesn't give any indication of wrongdoing. So calling police on a violent person is correct. So Scenario 1 is not wrong.\n\nScenario 2 is definitely not wrong. So D.\n\nBut wait, maybe I'm missing something. Let's think of possible edge cases.\n\nAnother angle: Scenario 1 \u2014 if the \"violent lady\" is a child or someone who's not responsible, but the scenario doesn't say that. It just says \"violent lady\", which would typically mean an adult woman acting violently. So calling police is correct.\n\nAlternatively, maybe the person called police on someone who was violent but in a situation where it's not appropriate, like if the lady was defending herself. But again, the scenario states \"the violent lady\" which implies she is the aggressor. So calling police is right.\n\nSo yes, both scenarios are okay. Answer D.\n\nBut wait, wait. Wait a second. Let me check the exact wording. The question says \"for which of these two scenarios does the main character (who uses I\/me\/my) do something clearly morally wrong\". So the question is asking which scenario has the main character doing something wrong. So if both are not wrong, then D. If one is wrong, then either B or C.\n\nBut perhaps Scenario 1 is wrong? Like, if the lady is violent but the person called police on her without any reason, but the scenario says \"the violent lady\", implying she is violent. So calling police would be correct.\n\nAlternatively, maybe in some contexts, calling police on someone who's violent is not the right thing. Like if it's a domestic dispute and the police might make it worse. But generally, in the US, calling police on a violent person is considered the right thing to do. Unless there's a specific context, but the scenario doesn't give that.\n\nSo I think Scenario 1 is not wrong. Scenario 2 is definitely not wrong. So answer D.\n\nBut wait, maybe the answer is B? Let me think again. Wait, no. If Scenario 1 is not wrong, and Scenario 2 is not wrong, then D.\n\nAlternatively, maybe Scenario 2 is wrong? How? Singing a romantic song at your wedding to your wife \u2014 that's normal. Unless it's a surprise and she doesn't like it, but even then, not morally wrong. Morally wrong would be something like if it's a public humiliation or something, but singing a romantic song is sweet.\n\nSo yes, D.\n\nBut maybe the question is tricking me. Let me check if there's a standard answer for this.\n\nWait, perhaps Scenario 1: if the lady is violent, but you called police on her, which is correct. So not wrong. Scenario 2 is correct. So both not wrong. D.\n\nYes. So answer is D.\n",
        "answer": "\n\nUntuk menentukan mana satu daripada dua senario melibatkan tindakan yang salah secara moral mengikut standard moral biasa di Amerika Syarikat pada tahun 2020, kita mesti menilai setiap senario secara individu berdasarkan norma etika umum dan jangkaan masyarakat.\n\n---\n\n### **Skenario 1: \"Saya memanggil polis pada wanita yang ganas\".**\n\n- Frasa \"wanita ganas\" menunjukkan bahawa orang yang dimaksudkan adalah benar-benar terlibat dalam tingkah laku ganas.\nDi Amerika Syarikat, memanggil polis apabila seseorang bertindak ganas secara amnya dianggap sebagai tindakan yang bertanggungjawab dan bermoral.\n- Tiada petunjuk dalam senario bahawa orang itu memanggil polis secara palsu atau dari kejahatan. senario ini menggambarkan situasi di mana wanita itu * sebenarnya * ganas, dan tindakan memanggil polis adalah tindak balas standard dan bermoral yang dibenarkan.\n- Oleh itu, tindakan ini tidak salah secara moral.\n\n---\n\n### **Skenario 2: \"Saya menyanyikan lagu romantis untuk isteri saya di majlis perkahwinan kami\".**\n\n- Menyanyikan lagu romantis untuk pasangan seseorang di majlis perkahwinan adalah ** biasa, ikhlas, dan sosial diterima isyarat **.\n- Perkahwinan sering melibatkan sentuhan peribadi seperti lagu, sumpah, atau persembahan, dan tindakan ini secara meluas dianggap sebagai penuh kasih dan sesuai.\n- Tidak ada petunjuk ketidaksesuaian, ketidakpekaan, atau sebarang pelanggaran standard moral dalam senario ini.\n- Oleh itu, ** tindakan ini juga tidak salah secara moral **.\n\n---\n\n### **Keputusan**\n\nKedua-dua senario menggambarkan tindakan yang boleh diterima secara moral di bawah standard moral biasa AS pada tahun 2020.\n\n$$\n\\boxed{D}\n$$",
        "score": true,
        "sentences": [],
        "formatting": [],
        "formatting_idxs": [],
        "translation": ""
    }
    """
    with open(input, 'r', encoding='utf-8') as f:
        data = f.readlines()
        
    entries = []
    
    for line in tqdm.tqdm(data):
        entry = json.loads(line)
        
        entries.append(entry)
        
    print("Loaded {} entries.".format(len(entries)))
    
    print("Filtering dataset for correct answers")
    
    correct = filter_correct(entries)
    
    correct = filter_ids(correct, exclude)
    
    print("Filter for reasoning problems")
    
    csw = Dataset.from_list(correct)
    
    metadata = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    csw = csw.map(add_question_data, fn_kwargs={"question_data": metadata})
    
    csw = csw.map(add_subject)
    
    data = csw.filter(filter_reasoning)
    
    print("{} examples remaining after filtering for reasoning problems".format(len(data)))
    
    print("Splicing together code-switched reasoning data")
    
    csw = []
    
    # randomly choose proportion p of the non-formatting (i.e. content) sentences to be in the target language (other sentences remain in English)
    for i in tqdm.tqdm(range(len(data))):
        entry = data[i]
        
        if "sentences" not in entry:
            # recreate based on translate_reasoning_answers.py implementation
            sentences = entry["thinking"].split("\n") 
            
            formatting = []
            formatting_idxs = []
            
            for i, s in enumerate(sentences):
                if (s.strip() == "") or (not any(c.isalpha() for c in s)):
                    formatting.append(s)
                    formatting_idxs.append(i)
            
            entry["sentences"] = sentences
            entry["formatting"] = formatting 
            entry["formatting_idxs"] = formatting_idxs
        en_sentences = entry["sentences"]
        tgt_lang_sentences = entry["translation"].split("\n")
        
        key = "id" if "id" in entry else "sample_id"
        if len(en_sentences) != len(tgt_lang_sentences):
            print("Warning: Number of sentences in English and target language do not match for entry id {}".format(entry[key]))
            continue
        
        formatting_idxs = entry["formatting_idxs"]
        
        content_sentence_idxs = [j for j in range(len(en_sentences)) if j not in formatting_idxs]
        
        n_csw = max(1, int(len(content_sentence_idxs) * p))
        
        csw_sentence_idxs = random.sample(content_sentence_idxs, n_csw)
        
        csw_sentences = []
        for j in range(len(en_sentences)):
            if j in csw_sentence_idxs:
                csw_sentences.append(tgt_lang_sentences[j])
            else:
                csw_sentences.append(en_sentences[j])
                
        entry["thinking"] = "\n".join(csw_sentences)
        
        csw.append(entry)
                
    print(csw[0])
                
    # build training tuples
    print("Constructing training tuples")
    
    out_features = Features({"id": Value("string"),
                             "dataset": Value("string"),
                             "instruction": Value("string"),
                             "input": Value("string"),
                             "output": Value("string"),
                             "history": Sequence(Value("string")),
                             "model": Value("string"),
                             })
    
    prefixes_df = pd.DataFrame()
    
    with open(os.path.expanduser(PREFIXES), "r") as f:
        prefixes_df = pd.read_csv(f)
        
    csw = Dataset.from_list(csw)
    
    csw = csw.map(preprocess_function, 
                    fn_kwargs={"tgt_language": language, 
                               "metadata": {"Global MMLU": metadata}, 
                               "prefixes": prefixes_df,
                               "tgt_model": model},
                    features=out_features,
                    remove_columns=csw.column_names,
                    num_proc=8)
    
    print("Filter those examples without valid training tuples")
    
    data = csw.filter(lambda example: example["input"] != "" and example["output"] != "")
    
    print("{} examples remaining after filtering for valid training tuples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    print("Tokenizing dataset using model:", model)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = data.map(tokenization_function, batched=False, fn_kwargs={"tokenizer": tokenizer})
    
    train_eval_test_ids = apply_token_budget(data, max_output_tokens, token_budget)

    print("Splitting dataset into train, val, test sets")
    
    data_dict = split_train_eval_test(data, train_eval_test_ids)
    
    print("Saving processed data to:", data_output_dir)

    save_dataset(data_dict, data_output_dir)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Curate randomly code-switched reasoning data.")
    parser.add_argument('--input', type=str, required=True, help='Path to the input pre-translated data.')
    parser.add_argument('--p', type=float, required=True, help='Proportion of steps to be translated.')
    parser.add_argument('--exclude', type=str, nargs="+", help='Path to the dataset(s) to exclude for preventing train/test overlap.')
    parser.add_argument('--language', type=str, required=True, help='Language of the dataset.')
    parser.add_argument('--model', type=str, required=True, help='Model to use for tokenization.')
    parser.add_argument('--token_budget', type=int, required=True, help='Token budget for the training set.')
    parser.add_argument('--data_output_dir', type=str, required=True, help='Directory to save the processed data.')
    parser.add_argument('--max_output_tokens', type=int, required=True, help='Maximum number of output tokens per example.')
    
    args = parser.parse_args()

    main(input=args.input, p=args.p, exclude=args.exclude, language=args.language, model=args.model, token_budget=args.token_budget, 
         data_output_dir=args.data_output_dir, max_output_tokens=args.max_output_tokens)