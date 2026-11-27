# postprocess_lid.py
# Usage:
# python <input_dir> <output_jsonl>
import argparse
from datasets import load_dataset
import json
import os
import pandas as pd
import re
import tqdm

LANGUAGES = {
        # Global MMLU languages
        "Amharic": "am",
        "Arabic": "ar",
        "Bengali": "bn",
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
        "Turkish": "tr",
        "Ukrainian": "uk",
        "Vietnamese": "vi",
        "Yoruba": "yo",
        "Chinese": "zh",
    }

PIQA_LANGUAGES = {
    
        # Global PIQA languages
        "Albanian": "sq",
        "Amharic": "am",
        "Arabic": "ar",
        "Assamese": "as",
        "Azerbaijani": "az",
        "Bengali": "bn",
        "Bambara": "bm",
        "Balochi": "bal",
        "Belarusian": "be",
        "Haryanvi": "bgc",
        "Bhojpuri": "bho",
        "Bosnian": "bs",
        "Braj": "bra",
        "Burushaski": "bsk",
        "Batak Karo": "btx",
        "Bulgarian": "bg",
        "Catalan": "ca",
        "Czech": "cs",
        "German": "de",
        "Dhundari": "dhd",
        "Zarma": "dje",
        "Ekpeye": "ekp",
        "Greek": "el",
        "English": "en",
        "Spanish": "es",
        "Estonian": "et",
        "Basque": "eu",
        "Persian": "fa",
        "Finnish": "fi",
        "Filipino": "fil",
        "Faroese": "fo",
        "French": "fr",
        "Galician": "gl",
        "Gujarati": "gu",
        "Hausa": "ha",
        "Hawaiian": "haw",
        "Hebrew": "he",
        "Hindi": "hi",
        "Croatian": "hr",
        "Hungarian": "hu",
        "Armenian": "hy",
        "Igbo": "ig",
        "Indonesian": "id",
        "Idoma": "idu",
        "Icelandic": "is",
        "Italian": "it",
        "Japanese": "ja",
        "Javanese": "jv",
        "Isoko": "iso",
        "Georgian": "ka",
        "Kazakh": "kk",
        "Kannada": "kn",
        "Korean": "ko",
        "Kurdish": "ku",
        "Kyrgyz": "ky",
        "Lingala": "ln",
        "Lithuanian": "lt",
        "Marwari": "rwr",
        "Chakavian": "ckm",
        "Sanskrit": "sa",
        "Danish": "da",
        "Luo": "luo",
        "Macedonian": "mk",
        "Malagasy": "mg",
        "Malayalam": "ml",
        "Manipuri": "mni",
        "Marathi": "mr",
        "Malay": "ms",
        "Nagamese": "nag",
        "Nepali": "ne",
        "Dutch": "nl",
        "Norwegian Bokmål": "nb",
        "Norwegian Nynorsk": "nn",
        "Odia": "or",
        "Panjabi": "pa",
        "Nigerian Pidgin": "pcm",
        "Polish": "pl",
        "Portuguese": "pt",
        "Romanian": "ro",
        "Russian": "ru",
        "Kinyarwanda": "rw",
        "Sindhi": "sd",
        "Sinhala": "si",
        "Slovak": "sk",
        "Slovenian": "sl",
        "Serbian": "sr",
        "Sundanese": "su",
        "Swahili": "sw",
        "Shekhawati": "swv",
        "Swedish": "sv",
        "Tamil": "ta",
        "Telugu": "te",
        "Thai": "th",
        "Turkish": "tr",
        "Uighur": "ug",
        "Ukrainian": "uk",
        "Urdu": "ur",
        "Urhobo": "urh",
        "Uzbek": "uz",
        "Vietnamese": "vi",
        "Yoruba": "yo",
        "Chinese": "zh",
        "Zulu": "zu",
        "None": "None",
}

def gather_gmmlu(inpath: str, outpath: str, language: str):
    ds = load_dataset("CohereLabs/Global-MMLU", language)["test"].to_pandas()
    
    nulls = 0
    
    with open(outpath, "w", encoding="utf8") as f_out:
        for subject in tqdm.tqdm(os.listdir(inpath), desc="Gathering Global MMLU data from {}".format(inpath)):
            test_dir = os.path.join(inpath, subject, "test")
            
            if not os.path.isdir(test_dir):
                # nothing to do for this subject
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
                
                lids = parse_lids(generation)
                
                sample_id = os.path.join(subject, "test", os.path.splitext(filename)[0])

                matches = ds.loc[ds["sample_id"] == sample_id]
                
                if matches.empty:
                    print(f"Warning: metadata row not found for sample_id {sample_id}")
                    continue
                
                metadata = matches.iloc[0]

                json.dump({
                    "prompt": prompt, "language": language, "lids": list(lids), "sample_id": sample_id, "subject": subject,
                    "subject_category": metadata.get("subject_category", ""), "question": metadata.get("question", ""),
                    "option_a": metadata.get("option_a", ""), "option_b": metadata.get("option_b", ""),
                    "option_c": metadata.get("option_c", ""), "option_d": metadata.get("option_d", ""),
                    "answer": metadata.get("answer", ""), "required_knowledge": metadata.get("required_knowledge", ""),
                    "time_sensitive": metadata.get("time_sensitive", ""), "reference": metadata.get("reference", ""),
                    "culture": metadata.get("culture", ""), "region": metadata.get("region", ""),
                    "country": metadata.get("country", ""), "cultural_sensitivity_label": metadata.get("cultural_sensitivity_label", ""),
                    "is_annotated": str(metadata.get("is_annotated", ""))
                }, f_out)
                
                f_out.write("\n")
                
                if lids == set():
                    nulls += 1
                    print("Warning: no languages identified for sample_id", sample_id)
                    print("Answer text:", generation)
                    
    print(f"Finished gathering LID outputs. {nulls} samples had no identified languages.")
                
def strip_nonalpha_ascii(s: str) -> str:
    return re.sub(r'[^A-Za-z]+', "", s)

def parse_lids(text: str, piqa: bool = False) -> set:
    try:
        pattern = re.compile(r"""(?:```([^`]+)```)|(?:`([^`]+)`)""", re.DOTALL | re.VERBOSE)
        
        matches = list(pattern.finditer(text))
        chunk = next((g for g in matches[-1].groups() if g), None) if matches else None
        if not chunk:
            chunk = text  # fallback
            
        cleaned_lids = set()
        
        lids = chunk.split(",")

        for lid in lids:
            lid = strip_nonalpha_ascii(lid).strip()
            
            if piqa:
                if lid in PIQA_LANGUAGES.values():
                    cleaned_lids.add(lid)
            else:
                if lid in LANGUAGES.values():
                    cleaned_lids.add(lid)

        if cleaned_lids:
            return cleaned_lids
        
       # Fallback: scan the whole text for double-quoted 2–4 letter codes
        for tok in re.findall(r'"([A-Za-z]{2,4})"', text):
            code = tok.lower()
            if piqa:
                if code in PIQA_LANGUAGES.values():
                    cleaned_lids.add(code)
            else:
                if code in LANGUAGES.values():
                    cleaned_lids.add(code)

        return cleaned_lids
    except Exception as e:
        print("Error parsing LID from text:", text)
        print(e)
        return set()
                
def _norm_source(row: dict):
    src = row.get("source_file")
    if src is None:
        return None
    s = str(src).strip()
    return s if s else None

def _same_group(prev: dict, cur: dict) -> bool:
    if prev["sample_id"] != cur["sample_id"]:
        return False

    prev_src = _norm_source(prev)
    cur_src = _norm_source(cur)

    # Only require source_file equality when either row provides it.
    if prev_src is not None or cur_src is not None:
        return prev_src is not None and cur_src is not None and prev_src == cur_src

    return True

def main(input_jsonl, jsonl_output, piqa):
    with open(input_jsonl, "r") as f_in, open(jsonl_output, "w", encoding="utf8") as f_out:
        rows = [json.loads(line) for line in f_in]

        # Parse LIDs per row first, preserving file order
        for row in rows:
            row["predicted_lid"] = parse_lids(row.get("lid_output", ""), piqa)

        if not rows:
            return

        cur_first = rows[0]
        cur_lids = set(cur_first["predicted_lid"])

        for row in tqdm.tqdm(rows[1:], total=max(len(rows) - 1, 0)):
            if _same_group(cur_first, row):
                cur_lids |= row["predicted_lid"]
            else:
                out = {
                    "sample_id": cur_first["sample_id"],
                    "predicted_lid": list(cur_lids),
                    "source_file": _norm_source(cur_first),
                }
                json.dump(out, f_out)
                f_out.write("\n")

                cur_first = row
                cur_lids = set(row["predicted_lid"])

        # flush last group
        out = {
            "sample_id": cur_first["sample_id"],
            "predicted_lid": list(cur_lids),
            "source_file": _norm_source(cur_first),
        }
        json.dump(out, f_out)
        f_out.write("\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_jsonl", type=str, help="Path to input JSONL containing LID outputs")
    parser.add_argument("jsonl_output", type=str, help="Path to output JSONL file")
    parser.add_argument("--piqa", action="store_true", help="Use Global PIQA language codes instead of Global MMLU ones")
    args = parser.parse_args()
    main(args.input_jsonl, args.jsonl_output, args.piqa)