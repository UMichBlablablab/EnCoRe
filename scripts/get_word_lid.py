# Usage: python scripts/get_word_lid.py <input_jsonl> <output_jsonl> --language <language>

import argparse
import fasttext
from GlotScript import sp
from huggingface_hub import hf_hub_download
import jieba
import json
from lingua import Language, LanguageDetectorBuilder
from myanmar_words import brake
import nagisa
from pythainlp.tokenize import Tokenizer
import re
import tqdm
from validate_word_lid import load_eng_dict
"""
{
    "prompt": "Berikut adalah soalan aneka pilihan (berserta jawapan) tentang fizik konseptual.\nKisi pembelauan bergantung kepada cahaya\n(A) gangguan\n(B) amplitud\n(C) variasi dalam kecerahan\n(D) yang terdiri daripada foton\nSila berikan alasan langkah demi langkah, dan letakkan jawapan akhir anda dalam \\boxed{}.\n",
    "input": "<|im_start|>user\nBerikut adalah soalan aneka pilihan (berserta jawapan) tentang fizik konseptual.\nKisi pembelauan bergantung kepada cahaya\n(A) gangguan\n(B) amplitud\n(C) variasi dalam kecerahan\n(D) yang terdiri daripada foton\nSila berikan alasan langkah demi langkah, dan letakkan jawapan akhir anda dalam \\boxed{}.\n<|im_end|>\n",
    "content": "<think>\nOkay, let's tackle this question. The question is in Malay, so I need to make sure I understand it correctly. The question is about \"Kisi pembelauan bergantung kepada cahaya\" which translates to \"Diffraction grating depends on light...\" and the options are A) interference, B) amplitude, C) variation in brightness, D) consisting of photons. The task is to provide a step-by-step explanation and then put the final answer in a box.\n\nFirst, I need to recall what a diffraction grating is. A diffraction grating is an optical component with a periodic structure that splits and diffracts light into several beams traveling in different directions. This phenomenon is due to the wave nature of light. When light passes through the grating, it undergoes diffraction, which is the bending of light around obstacles or through openings. However, the question mentions \"depends on light,\" so I need to figure out which of the options is the correct factor.\n\nLet me look at the options again:\n\nA) Interference\nB) Amplitude\nC) Variation in brightness\nD) Consisting of photons\n\nI remember that diffraction grating works based on the principle of interference. When light passes through the grating, each slit acts as a source of light waves. These waves then interfere with each other, creating an interference pattern. The interference is constructive or destructive depending on the path difference between the waves. So, the diffraction grating's ability to split light into different directions is due to the interference of light waves. Therefore, the answer might be A) interference.\n\nBut wait, let me think again. The question says \"depends on light.\" Maybe the options are about what the diffraction grating depends on. Wait, but the question might be phrased a bit differently. Let me check the original question again.\n\nOriginal question: \"Kisi pembelauan bergantung kepada cahaya\" which translates to \"Diffraction grating depends on light...\" So, the question is asking what the diffraction grating depends on in terms of light properties. Wait, but maybe there's a translation issue. Alternatively, perhaps the question is about the phenomenon that diffraction grating relies on. For example, diffraction grating relies on the wave nature of light, which includes interference. But the options are given as A to D.\n\nAlternatively, maybe the question is phrased as \"diffraction grating depends on light...\" and the options are properties of light. Let me think again. The options are: interference (A), amplitude (B), variation in brightness (C), consisting of photons (D). \n\nWait, diffraction grating is related to the wave properties of light, such as interference and diffraction. But the question is asking what the diffraction grating depends on. So, if the options are about the factors that the diffraction grating depends on, then the answer is interference. Because the diffraction grating works by causing interference of the light waves. \n\nBut let me check each option:\n\nA) Interference: Yes, because the diffraction grating causes interference patterns. \n\nB) Amplitude: The amplitude of light relates to brightness, but the diffraction grating's function isn't dependent on the amplitude of the light waves. It's more about the wavelength and the spacing of the grating. \n\nC) Variation in brightness: This might refer to the intensity pattern, which is a result of interference, but the grating itself doesn't depend on variation in brightness. \n\nD) Consisting of photons: Photons are particles of light, but the diffraction grating's operation is based on wave properties, not the particle nature. Although light can be described as photons, the diffraction effect is more about wave interference. However, some might argue that the wave-particle duality is involved. But in the context of diffraction gratings, the primary factor is interference, not the photon nature. \n\nSo, the correct answer should be A) interference. But wait, I need to make sure. Let me think again. The diffraction grating works because of the interference of light waves. When light passes through the grating, each slit emits waves that interfere with each other. The interference is constructive or destructive, leading to bright and dark fringes. Therefore, the diffraction grating's function is based on interference. So the answer is A.\n\nBut wait, the question is phrased as \"depends on light...\" Maybe there's a different interpretation. Let me check if any other option could be correct. \n\nOption D says \"consisting of photons.\" If the question is about the particle nature of light, then photons are involved. However, diffraction is a wave phenomenon. But in quantum mechanics, light can be considered as photons, and the diffraction pattern can be explained by the wave-particle duality. However, in classical physics, diffraction is explained by wave theory. So, depending on the context, the answer might vary. But in a conceptual physics question, it's more likely to be about wave interference. \n\nTherefore, the answer is A) interference. \n\nBut let me check again. The question is in Malay, and the options are given. Let me make sure that \"kisi pembelauan\" is diffraction grating. Yes, \"kisi\" is grating, \"pembelauan\" is diffraction. So diffraction grating. \n\nSo, diffraction grating depends on light's interference. Therefore, answer A. \n\nAlternatively, could it be D? If the question is about the nature of light being made of photons, but that's more about the particle theory. However, diffraction is a wave phenomenon. So the answer is A. \n\nTherefore, the correct answer is A) interference.\n</think>\n\n### **Penjelasan Langkah Demi Langkah**\n\n1. **Pemahaman Konsep Kisi Pembelauan (Diffraction Grating):**  \n   Kisi pembelauan adalah komponen optik yang mempunyai struktur berkala (seperti celah sempit atau pita) yang membolehkan cahaya melewati atau dipantulkan. Fenomena ini bergantung pada sifat gelombang cahaya, terutama **pembelauan** dan **interferensi**.\n\n2. **Fungsi Kisi Pembelauan:**  \n   Kisi pembelauan bekerja dengan memisahkan cahaya menjadi berbagai arah yang berbeda. Ini terjadi karena cahaya yang melewati celah kisi mengalami pembelauan, dan gelombang-gelombang tersebut berinterferensi satu sama lain. Hasil interferensi ini menghasilkan pola terang dan gelap (fringes) yang bergantung pada panjang gelombang cahaya dan jarak antar celah kisi.\n\n3. **Analisis Pilihan Jawapan:**  \n   - **(A) Gangguan (Interference):**  \n     Interferensi adalah fenomena utama yang menyebabkan pola cahaya pada kisi pembelauan. Gelombang cahaya yang melewati celah kisi saling berinterferensi, menghasilkan konstruktif (terang) dan destruktif (gelap). Ini adalah asas utama kinerja kisi pembelauan.\n     \n   - **(B) Amplitud:**  \n     Amplitud berkaitan dengan kecerahan cahaya, tetapi bukan faktor utama yang menentukan fungsi kisi pembelauan. Amplitud tidak mempengaruhi pola interferensi yang terbentuk.\n     \n   - **(C) Variasi dalam Kecerahan:**  \n     Variasi kecerahan mungkin merupakan hasil dari interferensi, tetapi bukan faktor yang menyebabkan kisi pembelauan bekerja. Kecerahan tidak menjadi dasar prinsip kerja kisi pembelauan.\n     \n   - **(D) Yang Terdiri Daripada Foton:**  \n     Cahaya dapat dijelaskan sebagai foton (partikel) dalam teori kuantum, tetapi fenomena pembelauan dan interferensi lebih tepat dijelaskan melalui sifat gelombang cahaya. Dalam konteks konseptual fisik, kisi pembelauan lebih berkaitan dengan sifat gelombang daripada sifat partikel.\n\n4. **Kesimpulan:**  \n   Kisi pembelauan bergantung pada **interferensi** gelombang cahaya untuk menghasilkan pola cahaya yang terbentuk. Ini adalah prinsip utama yang menjelaskan fungsi kisi pembelauan.\n\n---\n\n### **Jawapan Akhir**  \n$$\n\\boxed{A}\n$$",
    "dataset": "Global MMLU",
    "src_lang": "ms",
    "tgt_lang": "ms",
    "tgt": "A",
    "language": "ms",
    "id": "conceptual_physics/test/111",
    "answer": "### **Penjelasan Langkah Demi Langkah**\n\n1. **Pemahaman Konsep Kisi Pembelauan (Diffraction Grating):**  \n   Kisi pembelauan adalah komponen optik yang mempunyai struktur berkala (seperti celah sempit atau pita) yang membolehkan cahaya melewati atau dipantulkan. Fenomena ini bergantung pada sifat gelombang cahaya, terutama **pembelauan** dan **interferensi**.\n\n2. **Fungsi Kisi Pembelauan:**  \n   Kisi pembelauan bekerja dengan memisahkan cahaya menjadi berbagai arah yang berbeda. Ini terjadi karena cahaya yang melewati celah kisi mengalami pembelauan, dan gelombang-gelombang tersebut berinterferensi satu sama lain. Hasil interferensi ini menghasilkan pola terang dan gelap (fringes) yang bergantung pada panjang gelombang cahaya dan jarak antar celah kisi.\n\n3. **Analisis Pilihan Jawapan:**  \n   - **(A) Gangguan (Interference):**  \n     Interferensi adalah fenomena utama yang menyebabkan pola cahaya pada kisi pembelauan. Gelombang cahaya yang melewati celah kisi saling berinterferensi, menghasilkan konstruktif (terang) dan destruktif (gelap). Ini adalah asas utama kinerja kisi pembelauan.\n     \n   - **(B) Amplitud:**  \n     Amplitud berkaitan dengan kecerahan cahaya, tetapi bukan faktor utama yang menentukan fungsi kisi pembelauan. Amplitud tidak mempengaruhi pola interferensi yang terbentuk.\n     \n   - **(C) Variasi dalam Kecerahan:**  \n     Variasi kecerahan mungkin merupakan hasil dari interferensi, tetapi bukan faktor yang menyebabkan kisi pembelauan bekerja. Kecerahan tidak menjadi dasar prinsip kerja kisi pembelauan.\n     \n   - **(D) Yang Terdiri Daripada Foton:**  \n     Cahaya dapat dijelaskan sebagai foton (partikel) dalam teori kuantum, tetapi fenomena pembelauan dan interferensi lebih tepat dijelaskan melalui sifat gelombang cahaya. Dalam konteks konseptual fisik, kisi pembelauan lebih berkaitan dengan sifat gelombang daripada sifat partikel.\n\n4. **Kesimpulan:**  \n   Kisi pembelauan bergantung pada **interferensi** gelombang cahaya untuk menghasilkan pola cahaya yang terbentuk. Ini adalah prinsip utama yang menjelaskan fungsi kisi pembelauan.\n\n---\n\n### **Jawapan Akhir**  \n$$\n\\boxed{A}\n$$",
    "reference": "A",
    "option_a": "gangguan",
    "option_b": "amplitud",
    "option_c": "variasi dalam kecerahan",
    "option_d": "yang terdiri daripada foton",
    "correct": true
}
"""

CODE2LANG = {"ms": Language.MALAY, "sw": Language.SWAHILI, "id": Language.INDONESIAN, "yo": Language.YORUBA,
             "hi": Language.HINDI, "ar": Language.ARABIC, "bn": Language.BENGALI, "de": Language.GERMAN,
             "es": Language.SPANISH, "fr": Language.FRENCH, "it": Language.ITALIAN, "ja": Language.JAPANESE,
             "ko": Language.KOREAN, "pt": Language.PORTUGUESE, "ru": Language.RUSSIAN, "th": Language.THAI,
             "zh": Language.CHINESE}

def main(input, output, language):
    english_words = {}
    model_path = ""
    model = None
    detector = None
    
    if language in CODE2LANG:
        languages = [Language.ENGLISH, CODE2LANG[language], Language.CHINESE]
        detector = LanguageDetectorBuilder.from_languages(*languages).build()
    elif (language == "am") or (language == "my"):
        print("Using GlotScript for {} language detection".format(language))
    elif language == "ig":
        print("Using fastText for Igbo language detection")
        model_path = hf_hub_download(repo_id="facebook/fasttext-language-identification", filename="model.bin")
        model = fasttext.load_model(model_path)
        
        english_words = load_eng_dict()
    else:
        raise ValueError(f"Unsupported language: {language}")

    with open(input, "r") as f, open(output, "w") as out:
        data = [json.loads(line) for line in f]
 
        for item in tqdm.tqdm(data):
            output_item = {
                "id": item["id"],
                "language": item["language"],
                "word_lids": [],
                "words": [],
                "prompt": item["prompt"],
                "input": item["input"],
                "content": item.get("content", ""),
                "dataset": item["dataset"],
                "src_lang": item.get("src_lang", item["language"]),
                "tgt_lang": item.get("tgt_lang", item["language"]),
                "tgt": item.get("tgt", item["reference"]),
                "reference": item["reference"],
                "option_a": item.get("option_a", ""),
                "option_b": item.get("option_b", ""),
                "option_c": item.get("option_c", ""),
                "option_d": item.get("option_d", ""),
                "correct": item.get("correct", None)
            }
            
            words = []
            if "content" in item:
                words = item["content"].replace("<think>", "")
                words = words.split("</think>")[0]
                words = words.split()
            elif "thinking" in item:
                words = item["thinking"].replace("<think>", "")
                
                # shouldn't be in parsed thinking, but check just in case
                if "</think>" in words:
                    words = words.split("</think>")[0]
                    
                words = words.split()
            
            cleaned_words = []
            lids = []
            for word in words:
                if (word.strip() == ""):
                    continue
                if (not any(c.isalpha() for c in word)):
                    lids.append("INDEPENDENT")
                    
                    word = word.strip()
                
                    cleaned_words.append(word)
                    
                    continue
                
                word = re.sub(r'^[^\w\s]+|[^\w\s]+$', '', word, flags=re.UNICODE).strip()
                    
                cleaned_words.append(word)
                
                if language in CODE2LANG:
                    detected_lid = detector.detect_language_of(word)
                        
                    if detected_lid is None:
                        print(f"Warning: Could not detect language for word: {word}")
                        detected_lid = "OTHER"
                        lids.append(detected_lid)
                    elif detected_lid.iso_code_639_1.name == "ZH": # need extra segmentation
                        zh_words = list(jieba.cut(word, cut_all=False))
                        
                        # replace last word entry with zh_words
                        cleaned_words = cleaned_words[:-1] + zh_words
                        
                        # expand detected_lid to match len(zh_words)
                        lids.extend([detected_lid.iso_code_639_1.name] * len(zh_words))
                    elif detected_lid.iso_code_639_1.name == "JA": # need extra segmentation for Japanese
                        ja_words = nagisa.tagging(word).words
                        # replace last word entry with ja_words
                        cleaned_words = cleaned_words[:-1] + ja_words
                        lids.extend([detected_lid.iso_code_639_1.name] * len(ja_words))
                    elif detected_lid.iso_code_639_1.name == "TH": # need extra segmentation for Thai
                        th_tokenizer = Tokenizer()
                        th_words = th_tokenizer.word_tokenize(word)
                        cleaned_words = cleaned_words[:-1] + th_words
                        lids.extend([detected_lid.iso_code_639_1.name] * len(th_words))
                    else:
                        lids.append(detected_lid.iso_code_639_1.name)
                            
                elif language == "am":
                    script_id = sp(word)
                    
                    if script_id[0] == "Ethi":
                        lid = "AM"
                        lids.append(lid)
                    elif script_id[0] == "Latn":
                        lid = "EN"
                        lids.append(lid)
                    elif script_id[0] == "Hani":
                        lid = "ZH"
                        
                        zh_words = list(jieba.cut(word, cut_all=False))
                                
                        # replace last word entry with zh_words
                        cleaned_words = cleaned_words[:-1] + zh_words
                        
                        lids.extend([lid] * len(zh_words))
                    else:
                        print(f"Warning: Unsupported script for Amharic language detection: {script_id[0]}")
                        print(f"Word: {word}")
                        lid = "OTHER"
                        lids.append(lid)
                elif language == "my":
                    script_id = sp(word)
                    
                    if script_id[0] == "Mymr":
                        lid = "MY"
                        
                        my_words = brake(word)
                        
                        cleaned_words = cleaned_words[:-1] + my_words
                        
                        lids.extend([lid] * len(my_words))
                    elif script_id[0] == "Latn":
                        lid = "EN"
                        lids.append(lid)
                    elif script_id[0] == "Hani":
                        lid = "ZH"
                        zh_words = list(jieba.cut(word, cut_all=False))
                                
                        # replace last word entry with zh_words
                        cleaned_words = cleaned_words[:-1] + zh_words
                        
                        lids.extend([lid] * len(zh_words))
                    else:
                        print(f"Warning: Unsupported script for Burmese language detection: {script_id[0]}")
                        print(f"Word: {word}")
                        lid = "OTHER"
                        lids.append(lid)
                elif language == "ig":
                    lid = model.predict(word.replace("\n", ""))[0][0].replace("__label__", "").split("_")[0]
                    
                    if lid == "ibo":
                        lid = "IG"
                        lids.append(lid)
                    elif lid == "eng":
                        lid = "EN"
                        lids.append(lid)
                    elif lid == "zho":
                        lid = "ZH"
                        zh_words = list(jieba.cut(word, cut_all=False))
                                
                        # replace last word entry with zh_words
                        cleaned_words = cleaned_words[:-1] + zh_words
                        
                        lids.extend([lid] * len(zh_words))
                    else:
                        # strip non-alpha characters from edges of word and check if English
                        word = word.strip(".,!?\"'()[]{}<>")
                        if word.lower() in english_words:
                            lid = "EN"
                            lids.append(lid)
                        else:
                            print(f"Warning: Other language detected: {lid}")
                            print(f"Word: {word}")
                        
                            lid = "OTHER"
                            lids.append(lid)

            output_item["word_lids"] = lids
            output_item["words"] = cleaned_words
            
            out.write(json.dumps(output_item) + "\n")
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=str, help="Input JSONL file")
    parser.add_argument("output", type=str, help="Output JSONL file")
    parser.add_argument("--language", type=str, required=True, help="Language of the content")
    
    args = parser.parse_args()
    main(args.input, args.output, args.language)