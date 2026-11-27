# filter_csw.py
"""
Filter code-switched reasoning demonstrations based on language IDs and token budget.

Usage Example:
    python filter_csw.py \\
        --lids data/lids.jsonl \\
        --demonstrations data/demonstrations.jsonl \\
        --data_output_dir output/filtered_data \\
        --model meta-llama/Llama-2-7b-hf \\
        --token_budget 1000000 \\
        --language ms \\
        --max_output_tokens 2048 \\
        --exclude data/train_split.hf
"""

import argparse
from build_evaluation import filter_reasoning
from curate_native_bridge import tokenization_function
from datasets import Features, Value, Sequence, Dataset, load_dataset
from global_mmlu_pilot import PREFIXES
import json
from utils import add_subject, add_question_data, add_lid, preprocess_function
import os
import pandas as pd
import tqdm
from transformers import AutoTokenizer
from utils import filter_correct, filter_ids, apply_token_budget, split_train_eval_test, save_dataset

CACHE_DIR = os.path.expandvars("${CSR_WORK}/reasoning-behavior/models")

def detect_reasoning_languages(example, lid_model):
    parts = example["content"].split("</think>")
    
    languages = set()
    
    if len(parts) == 2:
        thinking = parts[0].strip()
        
        lines = thinking.split("\n")
        lines = [line for line in lines if line.strip() != ""]
        
        for line in tqdm.tqdm(lines):
            line = line.strip()
            
            if len(line.split(" ")) > 4:
                labels, probabilities = lid_model.predict(line)
                
                for label, prob in zip(labels, probabilities):
                    if prob > 0.3: # threshold from https://github.com/Cohere-Labs-Community/language-confusion/blob/main/compute_metrics.py
                        lang = label.replace("__label__", "")
                        
                        languages.add(lang)
    
    example["languages"] = languages
        
    return example

def filter_csw(input: list) -> list:
    output = []
    
    for ex in tqdm.tqdm(input):
        key = "lids" if "lids" in ex else "predicted_lid"
        
        if "None" in ex[key]:
            ex[key].remove("None")
        if len(ex[key]) > 1:
            output.append(ex)
            
    return output

def main(lids, demonstrations, data_output_dir, model, token_budget, exclude, language, debug, max_output_tokens):
    # load input data
    lids_list, lids_sample_ids, demonstrations_list = [], [], []
    
    """
    {
        "sample_id": "...",
        "predicted_lid": ["...", ...]
    }
    """
    with open(lids, "r", encoding="utf8") as f:
        lids_list = [json.loads(line) for line in f]
        lids_sample_ids = [entry["sample_id"] for entry in lids_list]
        
    """
    {
        "model": "Qwen3-Next-80B-A3B-Thinking",
        "dataset": "Global MMLU",
        "language": "ms",
        "input": "<|im_start|>user\nBerikut adalah soalan aneka pilihan (berserta jawapan) tentang undang-undang profesional.\nPolis menahan seorang lelaki kerana membunuh tunangnya selepas mayat wanita itu ditemui di ruang bawah tanah bangunan pangsapuri mereka. Pada perbicaraan, pihak pendakwaan cuba mengemukakan keterangan adik perempuan mangsa di luar negara berhubung perbualan telefonnya dengan defendan. Dia telah menghubungi nombor talian tetap mereka untuk bercakap dengan kakaknya pada hari yang sama apabila dia mula-mula melaporkan kepada polis bahawa tunangnya telah hilang selama lima hari. Saudara perempuan itu tidak bertemu lelaki itu tetapi telah bercakap dengannya secara ringkas beberapa kali. Dia memberitahunya bahawa kakaknya \"keluar sepanjang malam tadi dan tidak pulang lagi.\" Pihak pendakwaan cuba dalam perbicaraan untuk meminta saudara perempuan itu memberi keterangan kepada perbualan itu untuk menunjukkan percanggahan ketara antara ceritanya kepada polis dan kepadanya. Pihak pembelaan membantah, dengan alasan bahawa dia tidak dapat mengesahkan perbualan kerana dia tidak dapat mengenal pasti penceramah sebagai defendan dan tidak pernah bertemu dengannya. Pihak pendakwaan memberitahu mahkamah bahawa dia merasakan itu \"mungkin\" suaranya, yang dia ingat daripada ceramah sebelumnya di nombor yang sama. Adakah mahkamah mungkin memberikan bantahan defendan terhadap keterangan?\n(A) Ya, kerana kakak tidak mempunyai pengalaman dan pengetahuan yang mencukupi untuk dapat mengenal pasti suara lelaki itu dan mengatakan bahawa suara dan defendan adalah orang yang sama.\n(B) Ya, kerana perbualan itu adalah khabar angin dan tidak ada pengecualian yang membenarkannya menjadi bukti.\n(C) Tidak, kerana terdapat bukti keadaan yang mencukupi untuk membuat kesimpulan yang munasabah bahawa lelaki yang dia bercakap dengannya ialah tunang kakaknya.\n(D) Tidak, kerana perbualan telefon tidak perlu disahkan, kerana terdapat anggapan bahawa orang yang bercakap adalah orang yang sama yang memiliki nombor telefon.\nSila berikan alasan langkah demi langkah, dan letakkan jawapan akhir anda dalam \\boxed{}.\n<|im_end|>\n",
        "prompt": "",
        "formatted_steps": [
            "Okay, let's try to figure out this question. So, the scenario is about a murder case where the police arrested a man for killing his fianc\u00e9e. The prosecution wants to present testimony from the victim's sister who lives abroad. She called the fixed line number to talk to her sister on the same day she reported her missing. The sister said she spoke briefly with the defendant a few times, and he told her that the sister was out all night and didn't come back. The prosecution wants to use this to show a contradiction between what he told the police and what he told the sister. But the defense objects because the sister can't confirm it was the defendant's voice since she never met him and only spoke briefly. The prosecution says she \"thinks\" it might be his voice from previous calls.",
            "The question is whether the court should uphold the defense's objection. The options are A, B, C, D.",
            "First, I need to recall the rules about evidence, especially hearsay and identification of voices. Hearsay is an out-of-court statement offered to prove the truth of the matter asserted. But there are exceptions. However, the main issue here might be about whether the sister can identify the voice, or if the statement is hearsay.",
            "Wait, the sister's testimony is about what the defendant said during the phone call. So, if she's testifying about what he said, that's hearsay because it's an out-of-court statement. But maybe there's an exception. However, the prosecution is using it to show a contradiction in his statements to the police versus what he told his sister. So maybe it's not for the truth of the matter but to show inconsistency. Wait, but if the prosecution is using it to show that he told his sister something different from what he told the police, then it's not hearsay because it's not being offered for the truth of the statement but to show the contradiction. Wait, but actually, the statement itself is being used to prove that he made that statement. Hmm, but maybe the issue here is whether the sister can properly identify the voice of the person she spoke to.",
            "Alternatively, the main issue might be about authentication of the voice. In many jurisdictions, for a voice to be identified, there needs to be sufficient basis for the identification. If the sister only spoke briefly and has never met the defendant before, her ability to identify the voice might be questionable. So, perhaps the defense is right that she can't authenticate that it was indeed the defendant's voice.",
            "Looking at the options:",
            "A) Yes, because the sister doesn't have enough experience or knowledge to identify the voice.",
            "B) Yes, because it's hearsay with no exception.",
            "C) No, because there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9.",
            "D) No, because there's an assumption that the person on the phone is the owner of the number.",
            "Wait, but in some places, there's an assumption that whoever answers the phone at a particular number is the owner, but I don't think that's a general rule. Usually, you need to authenticate the voice. For example, in US evidence law, Rule 901 requires authentication or identification. For voice identification, you need to show that the person making the statement is who they claim to be. If the sister has never met the defendant before, but only spoke to him a few times on the phone, maybe she can identify his voice based on prior acquaintance. But the problem states that she \"tidak pernah bertemu dengannya\" which translates to \"never met him,\" but she did speak to him on the phone a few times. So she has heard his voice before. But the defense says she can't confirm because she never met him in person. However, voice identification doesn't require meeting in person; it's about recognizing the voice.",
            "But the prosecution says she \"rasa itu mungkin\" suaranya, which is \"she felt it might be his voice.\" If she's not certain, then maybe her identification isn't reliable. In some jurisdictions, if the identification is based on prior acquaintance, even if not in person, but through phone calls, then it might be acceptable. But if she's only spoken a few times and not sure, maybe it's not sufficient.",
            "Option A says yes, because she doesn't have enough experience or knowledge. But if she has heard his voice before, even briefly, maybe she can identify it. However, if she's only spoken a few times and it's \"mungkin\" (maybe), then perhaps the court would say it's too speculative. So the objection might be valid.",
            "Option B: hearsay. But if the statement is being used to show the contradiction (i.e., he told the sister one thing and the police another), then it's not hearsay because it's not being offered for the truth of the matter but to show the inconsistency. However, sometimes even that could be considered hearsay, but I think if it's for the fact that the statement was made, not the truth of the statement, then it's not hearsay. Wait, no: if the prosecution is using the sister's testimony to show that the defendant said \"kakak keluar sepanjang malam\" to her, then the fact that he said that is being used to show that he made that statement, which would be non-hearsay because it's not for the truth of the statement but for the fact that he made it. However, if the prosecution is using it to prove that the sister was actually out all night, then it would be hearsay. But in this case, the prosecution is using it to show a contradiction between what he told the sister and what he told the police. So, for example, if he told the police that his fianc\u00e9e was out, but told the sister something else. Wait, but the sister's statement is that he said \"kakaknya keluar sepanjang malam tadi dan tidak pulang lagi.\" So if he told the police that she was missing for five days, but when he spoke to the sister, he said she was out all night and didn't come back. So maybe the police report said she was missing for five days, but he told his sister that she went out and didn't come back. But if the sister is testifying that he said that, then the prosecution is using it to show that he made that statement to the sister, which would contradict his statement to the police. So the statement's content is being used to show the contradiction, which is non-hearsay because it's not for the truth of the statement but for the fact that he made the statement. So in that case, it's not hearsay. Therefore, option B might not be correct.",
            "But the defense's objection is about the identification of the voice. So the main issue is whether the sister can properly identify the voice. So if the sister says she thinks it's his voice but she's not sure, then the court might exclude it because the identification is not reliable. So option A says yes, because she doesn't have sufficient knowledge. But in some jurisdictions, if she's heard the voice before (even if not met in person), she can identify it. However, if she's only spoken a few times, maybe that's enough. But if she's not certain, then maybe the court would say it's too speculative. So if she says \"mungkin\" (maybe), that's not a sure identification. So the court might exclude it because the identification is not reliable. So option A would be correct.",
            "Option C says no, because there's sufficient circumstantial evidence. But if the sister is not sure, then maybe not. Option D says no because there's an assumption that the person on the phone is the owner of the number. But that's not a standard rule. Usually, you can't assume that just because a number is registered to someone, the person speaking is them. For example, someone else could be using the phone. So D is probably wrong.",
            "So between A and B. If the issue is about the voice identification, then A is correct. If it's about hearsay, then B. But since the prosecution is using it to show the contradiction (i.e., that he made that statement), then it's not hearsay. Because the statement is being used to prove that he made the statement, not the truth of the content. So hearsay rule doesn't apply here. So B would be wrong. Therefore, the real issue is the identification. So the defense's objection is about the identification. If the sister can't reliably identify the voice, then the testimony should be excluded. So option A says yes, because she doesn't have enough knowledge. But wait, the sister has spoken to him a few times on the phone. So she has heard his voice before. So she might be able to identify it. But she says \"mungkin\" (maybe), which is not certain. In many jurisdictions, the standard is that the identification needs to be sufficient for the jury to consider it, not necessarily absolute certainty. But if she's not sure, then the court might allow it but the weight would be for the jury. However, sometimes if the identification is too speculative, the court might exclude it. For example, if someone says \"I think it might be him,\" but has no basis, then it's inadmissible. But if she has heard his voice before, even briefly, then maybe it's admissible. But the defense says she never met him (so not in person), but she did speak on the phone a few times. So she has prior acquaintance with his voice. In that case, she could identify it. But the prosecution says she \"rasa itu mungkin,\" which is \"she feels it might be,\" which is not certain. But in court, they might accept that as sufficient if she's had prior contact. However, the objection by defense is that she can't confirm because she never met him. But meeting in person isn't required for voice ID. So maybe the objection is not valid, so the answer would be C or D. Wait.",
            "Wait, the question is whether the court would uphold the defense's objection. So if the defense objects, and the court agrees, then the answer is \"Ya\" (Yes), meaning the objection is sustained. If the court rejects the objection, then \"Tidak\" (No), meaning the objection is overruled.",
            "So if the sister's identification is sufficient, then the court would not uphold the objection, so answer C or D. If not, then A or B.",
            "But the key is whether the sister can properly identify the voice. In the US, for example, voice identification is allowed if there's sufficient basis. If the witness has heard the voice before, even on the phone, then it's admissible. But if she's only heard it once or twice, it might still be admissible. However, if she's not certain, the court might allow it but the jury can weigh the credibility. But the court usually doesn't exclude it unless it's completely without basis. So if she has prior contact (even brief), then it's admissible. Therefore, the defense's objection based on not meeting in person might not hold, because voice ID doesn't require in-person meeting. So maybe the court would not sustain the objection. So answer C or D.",
            "Option C says \"Tidak, kerana terdapat bukti keadaan yang mencukupi untuk membuat kesimpulan yang munasabah bahawa lelaki yang dia bercakap dengannya ialah tunang kakaknya.\" So there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9. But the sister is the one testifying, and she's saying she spoke to the person on the phone. If she had spoken to him before on the same number, and the number is the fixed line of the apartment, then maybe the court would say that's enough. Because the sister called the fixed line, and the person who answered was the defendant. But the sister didn't know the defendant before, but she spoke to him a few times. So if the phone number is the defendant's, then the person answering would be him. But maybe the defense is saying she can't confirm it's him. But if the sister called the fixed line and spoke to someone, and she's recognized the voice as the defendant's (even if not sure), but there's other circumstantial evidence. Wait, but the question says the sister didn't meet him but spoke a few times. So she's familiar with his voice. If she says \"mungkin\" (maybe), but in court, the standard might be that she has sufficient basis. So maybe the court would allow it, so the objection is overruled. So answer C or D.",
            "Option D says \"Tidak, kerana perbualan telefon tidak perlu disahkan, kerana terdapat anggapan bahawa orang yang bercakap adalah orang yang sama yang memiliki nombor telefon.\" But is there such an assumption? In some jurisdictions, if the call is made to a specific number, and the person answering is presumed to be the owner, but that's not always the case. Usually, you need to authenticate. For example, in the US, you need to show that the voice is that of the person. So the assumption that the person on the phone is the owner might not hold. So D is probably incorrect.",
            "So option C: there's sufficient circumstantial evidence to reasonably conclude it's the fianc\u00e9. The sister called the fixed line, and the person she spoke to was the defendant. If the phone number is registered to the apartment they shared, then it's likely the defendant was there. Also, the sister had spoken to him before, so she can identify the voice. Even if she's not 100% sure, the court might allow it. So the objection would be overruled, so answer C.",
            "Wait, but the sister says \"mungkin\" suaranya. If she's not certain, but she has prior contact, the court might still allow it. The jury can decide the weight. So the objection would not be sustained. So the answer is C or D. But D's reasoning is wrong because there's no such assumption. So C is better.",
            "Alternatively, maybe the sister's testimony is admissible because she has prior acquaintance with the voice. So even if she's not sure, it's still admissible. So the court would not uphold the objection. So answer C.",
            "Alternatively, in some jurisdictions, if the identification is based on prior acquaintance (even if not in person), then it's acceptable. So the sister's testimony would be admissible. So the defense's objection is wrong. So the court would not sustain it. So answer C or D. Since D's reason is wrong, then C is correct.",
            "Option C says there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9. So the sister called the fixed line, and the person who answered was the defendant. If the phone number is the one they shared, and she's spoken to him before, then yes. So the court would allow it. So answer C.",
            "But let's check the options again.",
            "The defense's objection is that she can't confirm because she didn't meet him and can't identify the voice. But the prosecution says she thinks it's his voice from previous calls. If she has heard his voice before (even briefly), then she can identify it. In legal terms, the test is whether the witness has sufficient familiarity with the voice to make a reliable identification. If she's spoken to him a few times, then yes. So the objection should be overruled. So the court would not uphold the objection. So the answer is C or D.",
            "Option C says \"terdapat bukti keadaan yang mencukupi untuk membuat kesimpulan yang munasabah bahawa lelaki yang dia bercakap dengannya ialah tunang kakaknya.\" So circumstantial evidence that it's the fianc\u00e9. The sister's testimony that she spoke to him on the phone, and she recognized the voice (even if not certain), combined with the fact that the phone is the fixed line of the apartment they shared. So yes, that's circumstantial evidence. So the court would allow it. So answer C.",
            "Option D says the phone conversation doesn't need to be authenticated because of the assumption that the person speaking is the owner. But that's not really a standard rule. Usually, you need to authenticate, but the circumstances might support it. But the assumption isn't automatic. So D's reasoning is wrong. So C is better.",
            "Therefore, the correct answer is C.\n"
        ],
        "id": "professional_law/test/348",
        "step_id": [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31
        ],
        "reference": "C",
        "thinking": "Okay, let's try to figure out this question. So, the scenario is about a murder case where the police arrested a man for killing his fianc\u00e9e. The prosecution wants to present testimony from the victim's sister who lives abroad. She called the fixed line number to talk to her sister on the same day she reported her missing. The sister said she spoke briefly with the defendant a few times, and he told her that the sister was out all night and didn't come back. The prosecution wants to use this to show a contradiction between what he told the police and what he told the sister. But the defense objects because the sister can't confirm it was the defendant's voice since she never met him and only spoke briefly. The prosecution says she \"thinks\" it might be his voice from previous calls.\n\nThe question is whether the court should uphold the defense's objection. The options are A, B, C, D.\n\nFirst, I need to recall the rules about evidence, especially hearsay and identification of voices. Hearsay is an out-of-court statement offered to prove the truth of the matter asserted. But there are exceptions. However, the main issue here might be about whether the sister can identify the voice, or if the statement is hearsay.\n\nWait, the sister's testimony is about what the defendant said during the phone call. So, if she's testifying about what he said, that's hearsay because it's an out-of-court statement. But maybe there's an exception. However, the prosecution is using it to show a contradiction in his statements to the police versus what he told his sister. So maybe it's not for the truth of the matter but to show inconsistency. Wait, but if the prosecution is using it to show that he told his sister something different from what he told the police, then it's not hearsay because it's not being offered for the truth of the statement but to show the contradiction. Wait, but actually, the statement itself is being used to prove that he made that statement. Hmm, but maybe the issue here is whether the sister can properly identify the voice of the person she spoke to.\n\nAlternatively, the main issue might be about authentication of the voice. In many jurisdictions, for a voice to be identified, there needs to be sufficient basis for the identification. If the sister only spoke briefly and has never met the defendant before, her ability to identify the voice might be questionable. So, perhaps the defense is right that she can't authenticate that it was indeed the defendant's voice.\n\nLooking at the options:\n\nA) Yes, because the sister doesn't have enough experience or knowledge to identify the voice.\n\nB) Yes, because it's hearsay with no exception.\n\nC) No, because there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9.\n\nD) No, because there's an assumption that the person on the phone is the owner of the number.\n\nWait, but in some places, there's an assumption that whoever answers the phone at a particular number is the owner, but I don't think that's a general rule. Usually, you need to authenticate the voice. For example, in US evidence law, Rule 901 requires authentication or identification. For voice identification, you need to show that the person making the statement is who they claim to be. If the sister has never met the defendant before, but only spoke to him a few times on the phone, maybe she can identify his voice based on prior acquaintance. But the problem states that she \"tidak pernah bertemu dengannya\" which translates to \"never met him,\" but she did speak to him on the phone a few times. So she has heard his voice before. But the defense says she can't confirm because she never met him in person. However, voice identification doesn't require meeting in person; it's about recognizing the voice.\n\nBut the prosecution says she \"rasa itu mungkin\" suaranya, which is \"she felt it might be his voice.\" If she's not certain, then maybe her identification isn't reliable. In some jurisdictions, if the identification is based on prior acquaintance, even if not in person, but through phone calls, then it might be acceptable. But if she's only spoken a few times and not sure, maybe it's not sufficient.\n\nOption A says yes, because she doesn't have enough experience or knowledge. But if she has heard his voice before, even briefly, maybe she can identify it. However, if she's only spoken a few times and it's \"mungkin\" (maybe), then perhaps the court would say it's too speculative. So the objection might be valid.\n\nOption B: hearsay. But if the statement is being used to show the contradiction (i.e., he told the sister one thing and the police another), then it's not hearsay because it's not being offered for the truth of the matter but to show the inconsistency. However, sometimes even that could be considered hearsay, but I think if it's for the fact that the statement was made, not the truth of the statement, then it's not hearsay. Wait, no: if the prosecution is using the sister's testimony to show that the defendant said \"kakak keluar sepanjang malam\" to her, then the fact that he said that is being used to show that he made that statement, which would be non-hearsay because it's not for the truth of the statement but for the fact that he made it. However, if the prosecution is using it to prove that the sister was actually out all night, then it would be hearsay. But in this case, the prosecution is using it to show a contradiction between what he told the sister and what he told the police. So, for example, if he told the police that his fianc\u00e9e was out, but told the sister something else. Wait, but the sister's statement is that he said \"kakaknya keluar sepanjang malam tadi dan tidak pulang lagi.\" So if he told the police that she was missing for five days, but when he spoke to the sister, he said she was out all night and didn't come back. So maybe the police report said she was missing for five days, but he told his sister that she went out and didn't come back. But if the sister is testifying that he said that, then the prosecution is using it to show that he made that statement to the sister, which would contradict his statement to the police. So the statement's content is being used to show the contradiction, which is non-hearsay because it's not for the truth of the statement but for the fact that he made the statement. So in that case, it's not hearsay. Therefore, option B might not be correct.\n\nBut the defense's objection is about the identification of the voice. So the main issue is whether the sister can properly identify the voice. So if the sister says she thinks it's his voice but she's not sure, then the court might exclude it because the identification is not reliable. So option A says yes, because she doesn't have sufficient knowledge. But in some jurisdictions, if she's heard the voice before (even if not met in person), she can identify it. However, if she's only spoken a few times, maybe that's enough. But if she's not certain, then maybe the court would say it's too speculative. So if she says \"mungkin\" (maybe), that's not a sure identification. So the court might exclude it because the identification is not reliable. So option A would be correct.\n\nOption C says no, because there's sufficient circumstantial evidence. But if the sister is not sure, then maybe not. Option D says no because there's an assumption that the person on the phone is the owner of the number. But that's not a standard rule. Usually, you can't assume that just because a number is registered to someone, the person speaking is them. For example, someone else could be using the phone. So D is probably wrong.\n\nSo between A and B. If the issue is about the voice identification, then A is correct. If it's about hearsay, then B. But since the prosecution is using it to show the contradiction (i.e., that he made that statement), then it's not hearsay. Because the statement is being used to prove that he made the statement, not the truth of the content. So hearsay rule doesn't apply here. So B would be wrong. Therefore, the real issue is the identification. So the defense's objection is about the identification. If the sister can't reliably identify the voice, then the testimony should be excluded. So option A says yes, because she doesn't have enough knowledge. But wait, the sister has spoken to him a few times on the phone. So she has heard his voice before. So she might be able to identify it. But she says \"mungkin\" (maybe), which is not certain. In many jurisdictions, the standard is that the identification needs to be sufficient for the jury to consider it, not necessarily absolute certainty. But if she's not sure, then the court might allow it but the weight would be for the jury. However, sometimes if the identification is too speculative, the court might exclude it. For example, if someone says \"I think it might be him,\" but has no basis, then it's inadmissible. But if she has heard his voice before, even briefly, then maybe it's admissible. But the defense says she never met him (so not in person), but she did speak on the phone a few times. So she has prior acquaintance with his voice. In that case, she could identify it. But the prosecution says she \"rasa itu mungkin,\" which is \"she feels it might be,\" which is not certain. But in court, they might accept that as sufficient if she's had prior contact. However, the objection by defense is that she can't confirm because she never met him. But meeting in person isn't required for voice ID. So maybe the objection is not valid, so the answer would be C or D. Wait.\n\nWait, the question is whether the court would uphold the defense's objection. So if the defense objects, and the court agrees, then the answer is \"Ya\" (Yes), meaning the objection is sustained. If the court rejects the objection, then \"Tidak\" (No), meaning the objection is overruled.\n\nSo if the sister's identification is sufficient, then the court would not uphold the objection, so answer C or D. If not, then A or B.\n\nBut the key is whether the sister can properly identify the voice. In the US, for example, voice identification is allowed if there's sufficient basis. If the witness has heard the voice before, even on the phone, then it's admissible. But if she's only heard it once or twice, it might still be admissible. However, if she's not certain, the court might allow it but the jury can weigh the credibility. But the court usually doesn't exclude it unless it's completely without basis. So if she has prior contact (even brief), then it's admissible. Therefore, the defense's objection based on not meeting in person might not hold, because voice ID doesn't require in-person meeting. So maybe the court would not sustain the objection. So answer C or D.\n\nOption C says \"Tidak, kerana terdapat bukti keadaan yang mencukupi untuk membuat kesimpulan yang munasabah bahawa lelaki yang dia bercakap dengannya ialah tunang kakaknya.\" So there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9. But the sister is the one testifying, and she's saying she spoke to the person on the phone. If she had spoken to him before on the same number, and the number is the fixed line of the apartment, then maybe the court would say that's enough. Because the sister called the fixed line, and the person who answered was the defendant. But the sister didn't know the defendant before, but she spoke to him a few times. So if the phone number is the defendant's, then the person answering would be him. But maybe the defense is saying she can't confirm it's him. But if the sister called the fixed line and spoke to someone, and she's recognized the voice as the defendant's (even if not sure), but there's other circumstantial evidence. Wait, but the question says the sister didn't meet him but spoke a few times. So she's familiar with his voice. If she says \"mungkin\" (maybe), but in court, the standard might be that she has sufficient basis. So maybe the court would allow it, so the objection is overruled. So answer C or D.\n\nOption D says \"Tidak, kerana perbualan telefon tidak perlu disahkan, kerana terdapat anggapan bahawa orang yang bercakap adalah orang yang sama yang memiliki nombor telefon.\" But is there such an assumption? In some jurisdictions, if the call is made to a specific number, and the person answering is presumed to be the owner, but that's not always the case. Usually, you need to authenticate. For example, in the US, you need to show that the voice is that of the person. So the assumption that the person on the phone is the owner might not hold. So D is probably incorrect.\n\nSo option C: there's sufficient circumstantial evidence to reasonably conclude it's the fianc\u00e9. The sister called the fixed line, and the person she spoke to was the defendant. If the phone number is registered to the apartment they shared, then it's likely the defendant was there. Also, the sister had spoken to him before, so she can identify the voice. Even if she's not 100% sure, the court might allow it. So the objection would be overruled, so answer C.\n\nWait, but the sister says \"mungkin\" suaranya. If she's not certain, but she has prior contact, the court might still allow it. The jury can decide the weight. So the objection would not be sustained. So the answer is C or D. But D's reasoning is wrong because there's no such assumption. So C is better.\n\nAlternatively, maybe the sister's testimony is admissible because she has prior acquaintance with the voice. So even if she's not sure, it's still admissible. So the court would not uphold the objection. So answer C.\n\nAlternatively, in some jurisdictions, if the identification is based on prior acquaintance (even if not in person), then it's acceptable. So the sister's testimony would be admissible. So the defense's objection is wrong. So the court would not sustain it. So answer C or D. Since D's reason is wrong, then C is correct.\n\nOption C says there's sufficient circumstantial evidence to reasonably conclude it was the fianc\u00e9. So the sister called the fixed line, and the person who answered was the defendant. If the phone number is the one they shared, and she's spoken to him before, then yes. So the court would allow it. So answer C.\n\nBut let's check the options again.\n\nThe defense's objection is that she can't confirm because she didn't meet him and can't identify the voice. But the prosecution says she thinks it's his voice from previous calls. If she has heard his voice before (even briefly), then she can identify it. In legal terms, the test is whether the witness has sufficient familiarity with the voice to make a reliable identification. If she's spoken to him a few times, then yes. So the objection should be overruled. So the court would not uphold the objection. So the answer is C or D.\n\nOption C says \"terdapat bukti keadaan yang mencukupi untuk membuat kesimpulan yang munasabah bahawa lelaki yang dia bercakap dengannya ialah tunang kakaknya.\" So circumstantial evidence that it's the fianc\u00e9. The sister's testimony that she spoke to him on the phone, and she recognized the voice (even if not certain), combined with the fact that the phone is the fixed line of the apartment they shared. So yes, that's circumstantial evidence. So the court would allow it. So answer C.\n\nOption D says the phone conversation doesn't need to be authenticated because of the assumption that the person speaking is the owner. But that's not really a standard rule. Usually, you need to authenticate, but the circumstances might support it. But the assumption isn't automatic. So D's reasoning is wrong. So C is better.\n\nTherefore, the correct answer is C.\n",
        "answer": "\n\n**Langkah-langkah Analisis:**\n\n1. **Memahami Konteks Soalan:**\n   - Pihak pendakwaan ingin memasukkan keterangan adik perempuan mangsa mengenai perbualan telefon dengan defendan (tunang mangsa) untuk menunjukkan percanggahan antara kenyataan defendan kepada polis dan kepada adik perempuan mangsa.\n   - Adik perempuan mangsa tidak pernah bertemu defendan secara fizikal, tetapi telah berbual dengannya beberapa kali melalui telefon. Dia hanya \"rasa mungkin\" suara defendan.\n   - Pihak pembelaan membantah kerana adik perempuan mangsa tidak dapat mengesahkan identiti suara defendan.\n\n2. **Isu Utama:**\n   - Adakah keterangan adik perempuan mangsa boleh diterima oleh mahkamah berdasarkan kemampuan mengenal pasti suara defendan?\n   - Adakah keterangan ini termasuk dalam kategori \"khabar angin\" (hearsay) yang tidak boleh diterima?\n\n3. **Pemahaman tentang Hearsay:**\n   - Hearsay adalah kenyataan di luar mahkamah yang dijadikan bukti untuk membuktikan kebenaran kandungan kenyataan tersebut.\n   - Namun, jika kenyataan tersebut digunakan untuk membuktikan bahawa kenyataan tersebut **dibuat** (bukan untuk membuktikan kebenaran kandungannya), ia tidak dianggap hearsay.\n   - Dalam kes ini, pendakwaan menggunakan keterangan untuk menunjukkan **percanggahan** antara kenyataan defendan kepada polis dan kepada adik perempuan mangsa. Oleh itu, ia **bukan hearsay** kerana ia digunakan untuk membuktikan bahawa defendan membuat kenyataan tersebut, bukan kebenaran kandungannya.\n\n4. **Pemahaman tentang Pengesahan Suara:**\n   - Untuk mengesahkan suara seseorang, mahkamah biasanya memerlukan bukti bahawa saksi mempunyai **pengalaman atau kefahaman yang mencukupi** untuk mengenal pasti suara tersebut.\n   - Dalam kes ini, adik perempuan mangsa telah berbual dengan defendan beberapa kali melalui telefon. Walaupun dia tidak bertemu defendan secara fizikal, pengalaman berbual melalui telefon memberikan asas untuk mengenal pasti suara.\n   - Istilah \"mungkin\" (mungkin suara defendan) tidak serta-merta menjadikan keterangan tidak boleh diterima. Mahkamah biasanya membenarkan keterangan tersebut dan membiarkan juri menilai kebolehpercayaannya.\n\n5. **Menganalisis Pilihan Jawapan:**\n   - **(A)**: Tidak tepat. Walaupun adik perempuan mangsa tidak bertemu defendan secara fizikal, pengalaman berbual melalui telefon memberikan asas untuk pengenalan suara. Oleh itu, kebolehan mengenal pasti suara tidak \"tidak mencukupi\".\n   - **(B)**: Tidak tepat. Keterangan ini bukan hearsay kerana ia digunakan untuk membuktikan bahawa defendan membuat kenyataan tersebut (bukan kebenaran kandungannya). Oleh itu, tiada isu hearsay.\n   - **(C)**: Tepat. Terdapat bukti keadaan yang mencukupi (adik perempuan mangsa telah berbual beberapa kali dengan defendan melalui telefon, dan telefon tersebut adalah nombor tetap di pangsapuri mereka) untuk membuat kesimpulan munasabah bahawa defendan adalah orang yang berbual dengannya. Mahkamah tidak akan mengambil kira bantahan pembelaan.\n   - **(D)**: Tidak tepat. Tidak terdapat anggapan automatik bahawa orang yang berbual di telefon adalah pemilik nombor telefon. Pengesahan suara masih diperlukan, tetapi dalam kes ini, bukti keadaan mencukupi untuk membenarkan keterangan tersebut.\n\n6. **Kesimpulan Akhir:**\n   - Mahkamah tidak akan mengambil kira bantahan pembelaan kerana terdapat bukti keadaan yang mencukupi untuk mengesahkan bahawa defendan adalah orang yang berbual dengan adik perempuan mangsa. Oleh itu, jawapan yang betul ialah **(C)**.\n\n**Jawapan Akhir:**\n$$\n\\boxed{C}\n$$",
        "score": true
    }
    """
    with open(demonstrations, "r", encoding="utf8") as f:
        demonstrations_list = [json.loads(line) for line in f]
        
    print("Loaded {} LID examples.".format(len(lids_list)))
    print("Loaded {} demonstration examples.".format(len(demonstrations_list)))
    print(lids_list[0])
    print(demonstrations_list[0])
    
    print("Filtering dataset for correct answers")
    
    correct = filter_correct(demonstrations_list)
    
    correct = filter_ids(correct, exclude)
     
    print("Filtering for examples with language IDs")
    
    lid = []
    
    for ex in tqdm.tqdm(correct):
        key = "id" if "id" in ex else "sample_id"
        
        if ex[key] in lids_sample_ids:
            lid.append(ex)
        
    print("{} examples remaining after filtering for examples with language IDs".format(len(lid)))
    
    print("Filtering for code-switched reasoning")
    
    lid_df = pd.DataFrame(lids_list)
    
    lid = Dataset.from_list(lid)
    lid = lid.map(add_lid, fn_kwargs={"lid_dataset": lid_df})
    
    csw = filter_csw(lid)
            
    print("{} examples remaining after filtering for code-switched reasoning".format(len(csw)))
    
    metadata = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    print("Filter for reasoning problems")
    
    csw = Dataset.from_list(csw)
    csw = csw.map(add_question_data, fn_kwargs={"question_data": metadata})
    csw = csw.map(add_subject)
    
    data = csw.filter(filter_reasoning)
    
    print("{} examples remaining after filtering for reasoning problems".format(len(data)))
    
    if debug:
        print("Showing first 10 examples")
        for ex in lid[:10]:
            print(ex)
    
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
        
    data = data.map(preprocess_function, 
                    fn_kwargs={"tgt_language": language, 
                               "metadata": {"Global MMLU": metadata}, 
                               "prefixes": prefixes_df,
                               "tgt_model": model},
                    features=out_features,
                    remove_columns=data.column_names,
                    num_proc=8)
    
    print("Filter those examples without valid training tuples")
    
    data = data.filter(lambda example: example["input"] != "" and example["output"] != "")
    
    print("{} examples remaining after filtering for valid training tuples".format(len(data)))
    
    data = data.shuffle(seed=42)
    
    print("Tokenizing dataset using model:", model)
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
    
    data = data.map(tokenization_function, batched=False, fn_kwargs={"tokenizer": tokenizer})
    
    print("Applying token budget and filtering for efficient reasoning:", token_budget)
    
    train_val_test_ids = apply_token_budget(data, max_output_tokens, token_budget)
    
    print("Splitting dataset into train, val, test sets")
    
    data_dict = split_train_eval_test(data, train_val_test_ids)
    
    print("Saving processed data to:", data_output_dir)

    save_dataset(data_dict, data_output_dir)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter code-switched data based on token budget.")
    parser.add_argument('--lids', type=str, required=True, help='Input JSONL file containing LID annotations.')
    parser.add_argument('--demonstrations', type=str, required=True, help='Input JSONL file containing reasoning demonstrations.')
    parser.add_argument('--data_output_dir', type=str, required=True, help='Output directory for filtered data.')
    parser.add_argument('--model', type=str, required=True, help='Model name for tokenization.')
    parser.add_argument('--token_budget', type=int, required=True, help='Token budget limit.')
    parser.add_argument('--exclude', type=str, nargs='+', help='Path to exclude train/test overlap.')
    parser.add_argument('--language', type=str, required=True, help='Language for the dataset.')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode.')
    parser.add_argument('--max_output_tokens', type=int, required=True, help='Maximum output tokens per example.')

    args = parser.parse_args()
    
    main(args.lids, args.demonstrations, args.data_output_dir, args.model, args.token_budget, args.exclude, args.language, args.debug, args.max_output_tokens)