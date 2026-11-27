# DATA = "data/lid-validation/combined-lid-outputs.jsonl"
DATA = "data/lid-validation/Qwen3.5-27B/lid-outputs.jsonl"
REFERENCE = "data/lid-validation/CSW-Reasoning-Experiments-instance-level-LID-validation.jsonl"


import json
from lid import CODE2LANGUAGE
import pandas as pd
from postprocess_lid import parse_lids
import tqdm

def lids2set(s: str) -> set:
    lids_list = [item.strip() for item in s.split(",") if item.strip() in CODE2LANGUAGE]
    return set(lids_list)

def main():
    with open(REFERENCE, 'r') as ref_f, open(DATA, 'r') as lid_f:
        reference = [json.loads(line) for line in ref_f]
        lids = [json.loads(line) for line in lid_f]

    lids_df = pd.DataFrame(lids)
    reference_df = pd.DataFrame(reference)
    
    print(lids_df.iloc[0])
    print(reference_df.iloc[0])
    
    merged = lids_df.merge(reference_df, left_on="sample_id", right_on="id", suffixes=('_pred', '_ref'))
    
    print("Merged {} rows".format(merged.shape[0]))
    print("Null rows:", merged.isnull().sum().sum())
    print(merged.iloc[0])
    
    # check types
    print(type(merged.iloc[0]["lid_output"]))
    print(type(merged.iloc[0]["tgt"]))
    
    merged["predicted_lid"] = merged["lid_output"].apply(parse_lids)
    merged["reference_lid"] = merged["tgt"].apply(lids2set)
    
    print(merged.iloc[0])
    
    instance_lids_ref = dict()
    predicted_instance_lids = dict()
    
    for _, row in tqdm.tqdm(merged.iterrows(), total=merged.shape[0], desc="Computing instance-level LID accuracy"):
        if row["id"] not in instance_lids_ref:
            instance_lids_ref[row["id"]] = row["reference_lid"]
        
        if row["id"] not in predicted_instance_lids:
            predicted_instance_lids[row["id"]] = row["predicted_lid"]
            
        else:
            predicted_instance_lids[row["id"]] = predicted_instance_lids[row["id"]].union(row["predicted_lid"])
            
    # compute accuracy
    correct = 0
    
    for sample in instance_lids_ref:
        preds = predicted_instance_lids[sample]
        if "None" in preds:
            preds.remove("None")
        if instance_lids_ref[sample] == preds:
            correct += 1
        else:
            print("Predicted LIDs:", predicted_instance_lids[sample])
            print("Reference LIDs:", instance_lids_ref[sample])
            print("Text:", merged.loc[merged["id"] == sample]["lid_prompt"].values[0])
            
    accuracy = correct / len(instance_lids_ref)
    print("Instance-level LID accuracy: {:.4f}".format(accuracy))
    
    
if __name__=="__main__":
    main()