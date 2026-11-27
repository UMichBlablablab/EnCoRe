# python prep_classification_data.py --input_file <input_parquet> --output_file <output_jsonl> --stratum_size <stratum_size> --exclude <exclude_list>
# input_file CSV should have fields: model,dataset,language,step_id,prompt,step_txt,question_id
import argparse
from datasets import load_from_disk
import json
import pandas as pd
import random
from tqdm import tqdm
import time

def clean_prompt(prompt):
    """
    Clean the prompt by removing specific tokens and unnecessary whitespace.
    """
    # Remove <｜begin▁of▁sentence｜> and <｜end▁of▁sentence｜> tokens
    cleaned_prompt = prompt.replace("<｜begin▁of▁sentence｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<｜end▁of▁sentence｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<|begin_of_text|>", "")
    cleaned_prompt = cleaned_prompt.replace("<|eot_id|>", "")
    cleaned_prompt = cleaned_prompt.replace("<bos>", "")
    cleaned_prompt = cleaned_prompt.replace("<end_of_turn>", "")

    # Remove <｜User ｜> and <｜Assistant ｜> tokens
    cleaned_prompt = cleaned_prompt.replace("<｜User ｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<｜User｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<｜Assistant ｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<｜Assistant｜>", "")
    cleaned_prompt = cleaned_prompt.replace("<|start_header_id|>user<|end_header_id|>", "")
    cleaned_prompt = cleaned_prompt.replace("<|start_header_id|>system<|end_header_id|>", "")
    cleaned_prompt = cleaned_prompt.replace("<start_of_turn>user", "")

    # Remove <think> and </think> tokens
    cleaned_prompt = cleaned_prompt.replace("<think>", "")
    cleaned_prompt = cleaned_prompt.replace("</think>", "")
    cleaned_prompt = cleaned_prompt.replace("detailed thinking on", "")

    cleaned_prompt = cleaned_prompt.strip()  # Remove leading and trailing whitespace

    return cleaned_prompt

def main(input, output, stratum_size, exclude, include, language_filter, dataset_filter):
    
    start_time = time.time()

    if exclude is not None and include != "":
        raise ValueError("Either --exclude or --include can be specified, but not both.")

    exclude_df = pd.DataFrame()
    include_df = pd.DataFrame()
    if exclude is not None:
        
        exclude_dfs = []
        
        for file in exclude:
            if not file.endswith(".jsonl"):
                print(f"Loading exclude list from HuggingFace dataset: {file}")

                dataset = load_from_disk(file)
                
                # Should have these fields: model,dataset,language,id
                exclude_df = pd.DataFrame(dataset)
                
                exclude_dfs.append(exclude_df)
            else:
                with open(file, 'r') as f:
                    exclude_df = pd.read_json(f, 
                                                lines=True, 
                                                dtype={"model": str, 
                                                    "dataset": str, 
                                                    "language": str, 
                                                    "input": str, 
                                                    "prompt": str, 
                                                    "formatted_steps": list, 
                                                    "id": str, 
                                                    "step_id": int, 
                                                    "reference": str, 
                                                    "thinking": str, 
                                                    "answer": str})
                    exclude_dfs.append(exclude_df)
        
            exclude_df = pd.concat(exclude_dfs, ignore_index=True)
            print("Loaded exclude list with shape:", exclude_df.shape)
            print(f"Time elapsed: {time.time() - start_time:.2f} seconds")
    elif include != "":
        include_df = pd.read_json(include, 
                                    lines=True, 
                                    dtype={"model": str, 
                                            "dataset": str, 
                                            "language": str, 
                                            "input": str, 
                                            "prompt": str, 
                                            "formatted_steps": list, 
                                            "id": str, 
                                            "step_id": int, 
                                            "reference": str, 
                                            "thinking": str, 
                                            "answer": str})

    # Load the input CSV file
    dfs = []
    for file in input:
        df = pd.read_parquet(file)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    
    df["step_txt"] = df["step_txt"].fillna("")
    print("Loaded input with shape:", df.shape)
    print(f"Time elapsed: {time.time() - start_time:.2f} seconds")

    df = df.drop_duplicates()
    print("Dropped duplicates, new shape:", df.shape)
    print(f"Time elapsed: {time.time() - start_time:.2f} seconds")

    # Group by question_id, model, dataset, language, and prompt
    grouped = df.groupby(["model", "dataset", "language"])
    print(f"Grouped dataframe into {len(grouped)} groups.")
    print(f"Time elapsed: {time.time() - start_time:.2f} seconds")

    group_keys = list(grouped.groups.keys())

    with open(output, 'w') as f:
        for group_keys in tqdm(group_keys, desc="Processing groups"):
            model, dataset, language = group_keys

            group_df = grouped.get_group(group_keys)

            # randomly shuffle question_ids list
            question_ids = group_df["question_id"].unique().tolist()
            random.shuffle(question_ids)

            count = 0
            idx = 0
            qid_groups = dict(tuple(group_df.groupby("question_id")))
            
            # use all data
            if stratum_size == -1:
                print(f"Using all data ({len(question_ids)}) instances for this stratum.")
                stratum_size = len(question_ids)

            with tqdm(total=min(stratum_size, len(question_ids)), desc=f"Sampling {model}-{dataset}-{language}") as pbar:
                while idx < len(question_ids) and count < stratum_size:
                    question_id = question_ids[idx]

                    # get rows corresponding to the current question_id
                    question_df = qid_groups[question_id]
                
                    # Sort within group by step_id
                    question_df = question_df.sort_values("step_id")

                    formatted_steps = question_df["step_txt"].tolist()

                    txt = "".join(formatted_steps).strip()

                    if "<｜User ｜>" in txt or "<｜User｜>" in txt or "<｜Assistant ｜>" in txt or "<｜Assistant｜>" in txt:
                        print(f"Skipping trace with <｜User ｜> or <｜Assistant ｜> token (indicating hallucinated multi-turn interaction) for question_id {question_id}, model {model}, dataset {dataset}, language {language}.")
                        idx += 1
                        pbar.update(1)
                        continue
                    elif "".join(formatted_steps).strip() == "":
                        print(f"Empty trace found for question_id {question_id}, model {model}, dataset {dataset}, language {language}. Skipping.")
                        idx += 1
                        pbar.update(1)
                        continue
                    elif len(formatted_steps) != max(question_df["step_id"]) + 1:
                        print(f"question_id={question_id}, step_ids={question_df['step_id'].tolist()}, len(formatted_steps)={len(formatted_steps)}, max+1={max(question_df['step_id'])+1}")
                        print(f"Skipping trace with mismatched number of steps for question_id {question_id}, model {model}, dataset {dataset}, language {language}.")
                        idx += 1
                        pbar.update(1)
                        continue
                    elif include != "":
                        if not any((include_df["model"] == model) & 
                                   (include_df["dataset"] == dataset) & 
                                   (include_df["language"] == language) & 
                                   (include_df["id"] == str(question_id))):
                            print(f"Excluding sample for question_id {question_id}, model {model}, dataset {dataset}, language {language} as it is not in the include list.")
                            idx += 1
                            pbar.update(1)
                            continue

                    prompt = ""

                    # empty prompt field
                    if dataset in {"Global MMLU Lite", "MMLU ProX Lite"}:
                        prompt = clean_prompt(question_df["input"].iloc[0])
                    
                    # non-empty prompt field: "s1K-1.1", "BBEH", "UniMoral", etc.
                    else:
                        prompt = question_df["prompt"].iloc[0]

                    data_row = {
                        "model": model,
                        "dataset": dataset,
                        "language": language,
                        "input": question_df["input"].iloc[0],
                        "prompt": prompt,
                        "formatted_steps": formatted_steps,
                        "id": str(question_id),
                        "step_id": question_df["step_id"].tolist(),
                        "reference": question_df["reference"].iloc[0],
                        "thinking": question_df["thinking"].iloc[0],
                        "answer": question_df["answer"].iloc[0],
                    }
                    
                    if language_filter is not None:
                        if language != language_filter:
                            idx += 1
                            pbar.update(1)
                            continue
                        
                    if dataset_filter is not None:
                        if dataset not in dataset_filter:
                            idx += 1
                            pbar.update(1)
                            continue

                    if exclude_df.shape[0] > 0:
                        if any(exclude_df["id"] == str(question_id)):
                            print(f"Excluding sample for question_id {question_id}.")
                            idx += 1
                            pbar.update(1)
                            continue

                    f.write(json.dumps(data_row) + '\n')

                    count += 1
                    idx += 1
                    pbar.update(1)

            print(f"Processed {count} samples for model {model}, dataset {dataset}, language {language}.")

    print(f"Data prepared and saved to {output}")
    print(f"Total time elapsed: {time.time() - start_time:.2f} seconds")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Prepare data for classification by classify_reasoning_types_batch.py")
    parser.add_argument("--input_file", nargs='+', required=True, help="List of input parquet files with reasoning traces")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSONL file for classification")
    parser.add_argument("--stratum_size", type=int, required=True, help="Size of each stratum for classification. Pass -1 to use all data.")
    parser.add_argument("--exclude", nargs="+", required=False, help="Path either a HuggingFace dataset or to jsonl produced by this script previously, to exclude those samples from the new output. Only one of --exclude or --include should be specified.")
    parser.add_argument("--include", type=str, default="", help="Path to jsonl produced by this script previously, to include only those samples in the new output. Only one of --exclude or --include should be specified.")
    parser.add_argument("--language", type=str, required=False, help="Language filter (optional)")
    parser.add_argument("--datasets", nargs='+', type=str, required=False, help="Dataset filter (optional)")
    args = parser.parse_args()

    main(args.input_file, args.output_file, args.stratum_size, args.exclude, args.include, args.language, args.datasets)