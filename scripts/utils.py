# utils.py
from global_mmlu_pilot import construct_prompt
from datasets import load_from_disk
import os
import tqdm

def add_lid(example, lid_dataset):
    key = "id" if "id" in example else "sample_id"
    lid_key = "id" if "id" in lid_dataset.columns else "sample_id"
    example["lids"] = lid_dataset.loc[lid_dataset[lid_key] == example[key], "predicted_lid"].values[0]
    
    return example

def add_subject(example):
    key = "id" if "id" in example else "sample_id"
    example["subject"] = example[key].split("/")[0]
    
    return example

def add_question_data(example, question_data):
    key = "id" if "id" in example else "sample_id"
    qdata = question_data.loc[question_data["sample_id"] == example[key]].iloc[0]
    
    example["question"] = qdata["question"]
    example["option_a"] = qdata["option_a"]
    example["option_b"] = qdata["option_b"]
    example["option_c"] = qdata["option_c"]
    example["option_d"] = qdata["option_d"]
    
    return example


def preprocess_function(example, tgt_language, metadata, prefixes, tgt_model):
    # fetch prompts and answers in tgt_language corresponding to question id in example
    end_think_tok = ""
    
    if tgt_model in {"Qwen/Qwen3-8B", "microsoft/Phi-4-reasoning", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"}:
        end_think_tok = "</think>"
    else:
        raise NotImplementedError("Unrecognized tgt_model: {}.".format(tgt_model))
    
    key = "id" if "id" in example else "sample_id"
    try:
        if example["dataset"] == "Global MMLU":
            question = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "question"].values[0]
            option_a = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_a"].values[0]
            option_b = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_b"].values[0]
            option_c = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_c"].values[0]
            option_d = metadata["Global MMLU"].loc[metadata["Global MMLU"]["sample_id"] == example[key], "option_d"].values[0]
            
            subject = example[key].split("/")[0]
            
            temp_example = {
                "question": question,
                "option_a": option_a,
                "option_b": option_b,
                "option_c": option_c,
                "option_d": option_d,
                "subject": subject,
                "id": example[key]
            }
            
            example["input"] = construct_prompt(example=temp_example,
                                                language=tgt_language,
                                                prefixes_df=prefixes)["prompt"]
            
            example["output"] = example["thinking"].strip() + end_think_tok + "\n\n" + example["answer"].strip()
        else:
            raise NotImplementedError("Unrecognized dataset: {}. Only Global MMLU supported currently.".format(example["dataset"]))

        example["history"] = []
        example["instruction"] = ""
        
    except ValueError as e:
        print(f"Error processing example id {example[key]}")
        example["input"] = ""
        example["output"] = ""
        example["history"] = []
        example["instruction"] = ""
        
    return {
        "id": str(example[key]),
        "dataset": str(example["dataset"]),
        "instruction": example["instruction"],
        "input": example["input"],
        "output": example["output"],
        "history": example["history"],
        "model": str(example.get("model", ""))
    }

def apply_token_budget(data, max_output_tokens, token_budget) -> dict:
    train_tokens = 0
    i = 0
    train_ids = []
    eval_test_ids = []

    while i < len(data):
        labels = data[i]["labels"]
        
        # count only non-ignored tokens (-100 marks ignored)
        non_ignored = sum(1 for t in labels if t != -100)
        
        if non_ignored <= max_output_tokens:
            if train_tokens + non_ignored > token_budget:
                eval_test_ids.append(i)
            else:
                train_ids.append(i)
                train_tokens += non_ignored
        
        i += 1
        
    print("{} examples selected for training set within token budget of {}".format(len(train_ids), token_budget))
    print("{} tokens in training set".format(train_tokens))
    print("{} examples selected for eval/test set".format(len(eval_test_ids)))
    
    return {
        "train_ids": train_ids,
        "eval_test_ids": eval_test_ids}

def filter_correct(data):
    correct = [d for d in data if d["score"] is True]
    
    print("{} examples remaining after filtering for correct answers".format(len(correct)))
    
    return correct

def filter_ids(data, exclude):
    exclude_ids = []
    
    if exclude is not None:
        print(f"Filtering out data from {exclude}")
        
        for path in exclude:
            exclude_data = load_from_disk(path)
    
            for i in tqdm.tqdm(range(len(exclude_data))):
                exclude_ids.append(exclude_data[i]["id"])

    print(f"Excluding {len(exclude_ids)} examples to prevent train/test overlap")
    
    if "id" in data[0]:
        data = [d for d in data if d["id"] not in exclude_ids]
    elif "sample_id" in data[0]:
        data = [d for d in data if d["sample_id"] not in exclude_ids]
    else:
        raise ValueError("Data examples do not contain 'id' or 'sample_id' fields for filtering.")
    
    print("{} examples remaining after excluding overlapping examples".format(len(data)))
    
    return data

def split_train_eval_test(data, train_eval_test_ids):
    data_dict = dict()
    data_dict["train"] = data.select(train_eval_test_ids["train_ids"])
    
    eval_test = data.select(train_eval_test_ids["eval_test_ids"])
    
    eval_test = eval_test.train_test_split(test_size=0.5, seed=42)
    data_dict["val"] = eval_test["train"]
    data_dict["test"] = eval_test["test"]
    
    return data_dict

def save_dataset(data_dict, data_output_dir):
    data_dict["train"].save_to_disk(os.path.join(data_output_dir, "train"))
    data_dict["val"].save_to_disk(os.path.join(data_output_dir, "val"))
    data_dict["test"].save_to_disk(os.path.join(data_output_dir, "test"))