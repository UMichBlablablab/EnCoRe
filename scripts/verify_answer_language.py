# verify_answer_language.py
# Usage: python verify_answer_language.py --input <input> --output <output> --threshold <threshold> --debug
import os
import argparse
from huggingface_hub import hf_hub_download
import json
import fasttext
import tqdm

CACHE_DIR = os.path.expandvars("${HF_HOME}")
DEBUG = False

def verify_answer_language(example, lid_model, threshold, language):
    global DEBUG
    
    lines = example["answer"].split("\n")
    lines = [line for line in lines if line.strip() != ""]
    
    languages = set()
    
    for line in tqdm.tqdm(lines):
        line = line.strip()
        
        if len(line.split()) <= 4: # see https://arxiv.org/pdf/2406.20052 for fastText min sequence length
            continue
        
        labels, probabilities = lid_model.predict(line)
        
        for label, prob in zip(labels, probabilities):
            if prob > threshold: # threshold from https://github.com/Cohere-Labs-Community/language-confusion/blob/main/compute_metrics.py
                lang = label.replace("__label__", "")
                
                languages.add(lang)
    
    if DEBUG: 
        print(example["answer"])
        print(languages)
                
    return len(languages) == 1 and language in languages

def main(input: str, output: str, threshold: float, language: str):
    """
    {
        "prompt": "<|im_start|>user\nYafuatayo ni maswali ya chaguo nyingi (pamoja na majibu) kuhusu fizikia ya dhana.\nChagua moja na toa moja tu ya chaguo la jibu:\nKikinzanishi cha 10-\u03a9 hubeba 10 A. Volteji kwenye kikinzanishi ni\n(A) 0\n(B) zaidi ya 0 lakini chini ya 10 V\n(C) 10 V\n(D) zaidi ya 10 V\nToa jibu lako la mwisho kama (A), (B), (C), au (D).\nJibu:\n<|im_end|>\n",
        "content": "Okay, let's see. The question is about a 10-\u03a9 resistor carrying 10 A of current. We need to find the voltage across the resistor. The options are A to D.\n\nHmm, I remember Ohm's Law from physics. Ohm's Law states that V = I * R, where V is voltage, I is current, and R is resistance. So if the resistance is 10 ohms and the current is 10 amps, then voltage should be 10 A multiplied by 10 \u03a9. Let me calculate that: 10 times 10 is 100. Wait, so V = 100 volts?\n\nBut looking at the options, none of them say 100 V. The options are (A) 0, (B) more than 0 but less than 10 V, (C) 10 V, (D) more than 10 V. Wait, that doesn't add up. Did I do something wrong?\n\nWait, maybe I misread the question. Let me check again. The resistor is 10-\u03a9, current is 10 A. So V = I*R = 10*10 = 100 V. But the options don't have 100 V. The highest option is D, which is more than 10 V. So 100 V is more than 10 V, so the answer should be D.\n\nBut wait, maybe there's a trick here. Is there any chance that the resistor is not following Ohm's law? But the question says it's a resistor, so it should be Ohmic. Unless it's a non-ohmic resistor, but the problem doesn't mention that. So I think we can safely apply Ohm's Law here.\n\nLet me check the options again. Option D is \"zaidi ya 10 V\" which means more than 10 V. Since 100 V is more than 10 V, D is correct. But why are the options so low? Maybe a typo in the problem? Like maybe the resistor is 1-\u03a9 instead of 10-\u03a9? But the user wrote 10-\u03a9. Hmm.\n\nWait, the user might have made a mistake in the problem, but as per the given info, it's 10 ohms and 10 amps. So V = 100 V. So answer D. But let's confirm once more.\n\nOhm's Law: V = IR. So 10 A * 10 \u03a9 = 100 V. So yes, 100 V is way more than 10 V, so answer D. The options given don't have 100 V, but D is \"more than 10 V\", which 100 is. So the correct choice is D.\n\nWait, but maybe the question is a trick question. For example, if the resistor is shorted or something, but no, it says it's a resistor carrying 10 A. So the voltage must be across it. So I think D is correct. The answer should be D.\n</think>\n\nKikinzanishi cha 10-\u03a9 kina kurekodi 10 A. Kulingana na Kanuni ya Ohm, Volteji (V) = Kurekodi (I) \u00d7 Kikinzanishi (R). Hivyo, V = 10 A \u00d7 10 \u03a9 = 100 V. Volteji 100 V ni \"zaidi ya 10 V\", ambalo ni kama kifungu cha jibu (D). \n\nJibu: (D)",
        "id": "conceptual_physics/test/121",
        "model": "Qwen/Qwen3-30B-A3B-Thinking-2507",
        "dataset": "Global MMLU",
        "language": "sw",
        "thinking": "Okay, let's see. The question is about a 10-\u03a9 resistor carrying 10 A of current. We need to find the voltage across the resistor. The options are A to D.\n\nHmm, I remember Ohm's Law from physics. Ohm's Law states that V = I * R, where V is voltage, I is current, and R is resistance. So if the resistance is 10 ohms and the current is 10 amps, then voltage should be 10 A multiplied by 10 \u03a9. Let me calculate that: 10 times 10 is 100. Wait, so V = 100 volts?\n\nBut looking at the options, none of them say 100 V. The options are (A) 0, (B) more than 0 but less than 10 V, (C) 10 V, (D) more than 10 V. Wait, that doesn't add up. Did I do something wrong?\n\nWait, maybe I misread the question. Let me check again. The resistor is 10-\u03a9, current is 10 A. So V = I*R = 10*10 = 100 V. But the options don't have 100 V. The highest option is D, which is more than 10 V. So 100 V is more than 10 V, so the answer should be D.\n\nBut wait, maybe there's a trick here. Is there any chance that the resistor is not following Ohm's law? But the question says it's a resistor, so it should be Ohmic. Unless it's a non-ohmic resistor, but the problem doesn't mention that. So I think we can safely apply Ohm's Law here.\n\nLet me check the options again. Option D is \"zaidi ya 10 V\" which means more than 10 V. Since 100 V is more than 10 V, D is correct. But why are the options so low? Maybe a typo in the problem? Like maybe the resistor is 1-\u03a9 instead of 10-\u03a9? But the user wrote 10-\u03a9. Hmm.\n\nWait, the user might have made a mistake in the problem, but as per the given info, it's 10 ohms and 10 amps. So V = 100 V. So answer D. But let's confirm once more.\n\nOhm's Law: V = IR. So 10 A * 10 \u03a9 = 100 V. So yes, 100 V is way more than 10 V, so answer D. The options given don't have 100 V, but D is \"more than 10 V\", which 100 is. So the correct choice is D.\n\nWait, but maybe the question is a trick question. For example, if the resistor is shorted or something, but no, it says it's a resistor carrying 10 A. So the voltage must be across it. So I think D is correct. The answer should be D.",
        "answer": "Kikinzanishi cha 10-\u03a9 kina kurekodi 10 A. Kulingana na Kanuni ya Ohm, Volteji (V) = Kurekodi (I) \u00d7 Kikinzanishi (R). Hivyo, V = 10 A \u00d7 10 \u03a9 = 100 V. Volteji 100 V ni \"zaidi ya 10 V\", ambalo ni kama kifungu cha jibu (D). \n\nJibu: (D)",
        "score": true,
        "translation": [
            {
                "translatedText": "Sawa, tuone. Swali ni kuhusu 10-\u03a9 resistor kubeba 10 A ya sasa. Tunahitaji kupata voltage kwenye kontena. Chaguo ni A hadi D. Hmm, nakumbuka Sheria ya Ohm kutoka kwa fizikia. Sheria ya Ohm inasema kwamba V = I * R, ambapo V ni voltage, mimi ni sasa, na R ni upinzani. Kwa hiyo ikiwa upinzani ni 10 ohms na sasa ni 10 amps, basi voltage inapaswa kuwa 10 A kuzidishwa na 10 \u03a9. Hebu nihesabu kwamba: mara 10 10 ni 100. Kusubiri, hivyo V = 100 volts? Lakini ukiangalia chaguzi, hakuna hata mmoja wao anayesema 100 V. Chaguo ni (A) 0, (B) zaidi ya 0 lakini chini ya 10 V, (C) 10 V, (D) zaidi ya 10 V. Kusubiri, hiyo haijumuishi. Je, nilifanya kitu kibaya? Subiri, labda nilisoma vibaya swali. Ngoja niangalie tena. Upinzani ni 10-\u03a9, sasa ni 10 A. Hivyo V = I * R = 10 * 10 = 100 V. Lakini chaguo hazina 100 V. Chaguo la juu ni D, ambalo ni zaidi ya 10 V. Kwa hiyo 100 V ni zaidi ya 10 V, hivyo jibu linapaswa kuwa D. Lakini kusubiri, labda kuna hila hapa. Je, kuna nafasi yoyote kwamba mpinzani hafuati sheria ya Ohm? Lakini swali linasema ni kupinga, kwa hivyo inapaswa kuwa Ohmic. Isipokuwa ni kipingamizi kisicho cha ohmic, lakini shida haijataja hilo. Kwa hivyo nadhani tunaweza kutumia Sheria ya Ohm hapa kwa usalama. Acha niangalie chaguzi tena. Chaguo D ni &quot;zaidi ya 10 V&quot; ambayo ina maana zaidi ya 10 V. Kwa kuwa 100 V ni zaidi ya 10 V, D ni sahihi. Lakini kwa nini chaguzi ni chini sana? Labda typo katika tatizo? Kama labda kipingamizi ni 1-\u03a9 badala ya 10-\u03a9? Lakini mtumiaji aliandika 10-\u03a9. Hmm. Subiri, mtumiaji anaweza kuwa amefanya makosa katika tatizo, lakini kulingana na maelezo uliyopewa, ni ohm 10 na ampea 10. Kwa hivyo V = 100 V. Kwa hivyo jibu D. Lakini hebu tuthibitishe mara nyingine tena. Sheria ya Ohm: V = IR. Kwa hiyo 10 A * 10 \u03a9 = 100 V. Kwa hiyo ndiyo, 100 V ni njia zaidi ya 10 V, hivyo jibu D. Chaguzi zilizotolewa hazina 100 V, lakini D ni &quot;zaidi ya 10 V&quot;, ambayo 100 ni. Kwa hivyo chaguo sahihi ni D. Subiri, lakini labda swali ni swali la hila. Kwa mfano, ikiwa kupinga ni fupi au kitu, lakini hapana, inasema ni kupinga kubeba 10 A. Kwa hiyo voltage lazima iwe juu yake. Kwa hivyo nadhani D ni sahihi. Jibu linapaswa kuwa D.",
                "input": "Okay, let's see. The question is about a 10-\u03a9 resistor carrying 10 A of current. We need to find the voltage across the resistor. The options are A to D.\n\nHmm, I remember Ohm's Law from physics. Ohm's Law states that V = I * R, where V is voltage, I is current, and R is resistance. So if the resistance is 10 ohms and the current is 10 amps, then voltage should be 10 A multiplied by 10 \u03a9. Let me calculate that: 10 times 10 is 100. Wait, so V = 100 volts?\n\nBut looking at the options, none of them say 100 V. The options are (A) 0, (B) more than 0 but less than 10 V, (C) 10 V, (D) more than 10 V. Wait, that doesn't add up. Did I do something wrong?\n\nWait, maybe I misread the question. Let me check again. The resistor is 10-\u03a9, current is 10 A. So V = I*R = 10*10 = 100 V. But the options don't have 100 V. The highest option is D, which is more than 10 V. So 100 V is more than 10 V, so the answer should be D.\n\nBut wait, maybe there's a trick here. Is there any chance that the resistor is not following Ohm's law? But the question says it's a resistor, so it should be Ohmic. Unless it's a non-ohmic resistor, but the problem doesn't mention that. So I think we can safely apply Ohm's Law here.\n\nLet me check the options again. Option D is \"zaidi ya 10 V\" which means more than 10 V. Since 100 V is more than 10 V, D is correct. But why are the options so low? Maybe a typo in the problem? Like maybe the resistor is 1-\u03a9 instead of 10-\u03a9? But the user wrote 10-\u03a9. Hmm.\n\nWait, the user might have made a mistake in the problem, but as per the given info, it's 10 ohms and 10 amps. So V = 100 V. So answer D. But let's confirm once more.\n\nOhm's Law: V = IR. So 10 A * 10 \u03a9 = 100 V. So yes, 100 V is way more than 10 V, so answer D. The options given don't have 100 V, but D is \"more than 10 V\", which 100 is. So the correct choice is D.\n\nWait, but maybe the question is a trick question. For example, if the resistor is shorted or something, but no, it says it's a resistor carrying 10 A. So the voltage must be across it. So I think D is correct. The answer should be D."
            }
        ]
    }
    """
    count = 0
    
    with open(input, 'r', encoding='utf-8') as infile, open(output, 'w', encoding='utf-8') as outfile:
        data = [json.loads(line) for line in infile]
        
        print("Loaded {} examples.".format(len(data)))
            
        lid_model_path = hf_hub_download(repo_id="facebook/fasttext-language-identification", filename="model.bin",
                                    cache_dir=CACHE_DIR)
        lid_model = fasttext.load_model(lid_model_path)
        
        for example in tqdm.tqdm(data):
            
            valid = verify_answer_language(example, lid_model, threshold, language)
            
            if valid:
                outfile.write(json.dumps(example) + "\n")
                
                count += 1

    print("Verified {} examples.".format(count))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Verify the language of model answers in a dataset.')
    parser.add_argument('--input', type=str, required=True, help='Path to the input dataset.')
    parser.add_argument('--output', type=str, required=True, help='Path to save the verification results.')
    parser.add_argument('--threshold', type=float, required=True, help='Probability threshold for language detection.')
    parser.add_argument('--language', type=str, required=True, help='Language code to verify against.')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode.')
    args = parser.parse_args()
    
    DEBUG = args.debug
    
    main(input=args.input, output=args.output, threshold=args.threshold, language=args.language)