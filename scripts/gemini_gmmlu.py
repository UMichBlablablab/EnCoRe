# gemini_gmmlu.py
# Usage:
#   python gemini_gmmlu.py \
#     --language <language> \
#     --requests_save_path <path_to_save_requests> \
#     --output_uri <output_uri> \
#     --temp <temperature> \
#     --top_p <top_p> \
#     --top_k <top_k> \
#     --max_toks <max_output_tokens>
#
# Example:
#   python gemini_gmmlu.py \
#     --language english \
#     --requests_save_path ./requests.jsonl \
#     --output_uri gs://my-bucket/responses/ \
#     --temp 0.0 --top_p 0.95 --top_k 40 --max_toks 256

""" Gemini request format:
{
  "cachedContent": string,
  "contents": [
    {
      "role": string,
      "parts": [
        {
          // Union field data can be only one of the following:
          "text": string,
          "inlineData": {
            "mimeType": string,
            "data": string
          },
          "fileData": {
            "mimeType": string,
            "fileUri": string
          },
          // End of list of possible types for union field data.

          "videoMetadata": {
            "startOffset": {
              "seconds": integer,
              "nanos": integer
            },
            "endOffset": {
              "seconds": integer,
              "nanos": integer
            },
            "fps": double
          }
        }
      ]
    }
  ],
  "systemInstruction": {
    "role": string,
    "parts": [
      {
        "text": string
      }
    ]
  },
  "tools": [
    {
      "functionDeclarations": [
        {
          "name": string,
          "description": string,
          "parameters": {
            object (OpenAPI Object Schema)
          }
        }
      ]
    }
  ],
  "safetySettings": [
    {
      "category": enum (HarmCategory),
      "threshold": enum (HarmBlockThreshold)
    }
  ],
  "generationConfig": {
    "temperature": number,
    "topP": number,
    "topK": number,
    "candidateCount": integer,
    "maxOutputTokens": integer,
    "presencePenalty": float,
    "frequencyPenalty": float,
    "stopSequences": [
      string
    ],
    "responseMimeType": string,
    "responseSchema": schema,
    "seed": integer,
    "responseLogprobs": boolean,
    "logprobs": integer,
    "audioTimestamp": boolean,
    "thinkingConfig": {
      "thinkingBudget": integer
    }
  },
  "labels": {
    string: string
  }
}
"""
import argparse
from datasets import load_dataset, Dataset
import json
import global_mmlu_pilot
from google import genai
from google.cloud import storage
from google.api_core.exceptions import PreconditionFailed
from google.genai.types import CreateBatchJobConfig, JobState, HttpOptions
import pandas as pd
import prompt_global_mmlu
import time
import tqdm

def build_request(item, config):
    contents = [{"role": "user",
                 "parts": [
                     {"text": item["prompt"]}
                 ]}]
    
    return {"request": {"contents": contents,
            "generationConfig": config}
    }

def upload_blob(bucket_name, source_file_name, destination_blob_name):
    """Uploads a file to the bucket."""
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)

    # Try uploading with precondition "if_generation_match=0" (fail if object exists)
    # If the object already exists, retry without the precondition (overwrite).
    try:
        blob.upload_from_filename(source_file_name, if_generation_match=0)
    except PreconditionFailed:
        # object exists; overwrite by retrying upload without precondition
        print(f"Precondition failed: {destination_blob_name} already exists in bucket {bucket_name}. Overwriting.")
        blob.upload_from_filename(source_file_name)

    print(f"File {source_file_name} uploaded to {destination_blob_name}.")
    
def main(language: str, requests_save_path: str, requests_load_path: str, output_uri: str, temp: float, top_p: float, 
         top_k: int, max_toks: int, debug: bool):
    ds = None
    
    if requests_load_path is None:
    
        lite = load_dataset("CohereLabs/Global-MMLU-Lite", language, split="test")
        
        full = load_dataset("CohereLabs/Global-MMLU", language, split="test")
        
        # filter out Global MMLU Lite IDs from Global MMLU data to avoid duplicates
        lite_ids = set(lite["sample_id"])
        
        ds = full.filter(lambda x: x["sample_id"] not in lite_ids)
        
        subjects_df = pd.read_csv(prompt_global_mmlu.PROMPTS)
        subjects = {"en": dict(zip(subjects_df["raw"], subjects_df["en"])),
                    "zh": dict(zip(subjects_df["raw"], subjects_df["zh"]))}
        
        if debug:
            ds = ds[:10]
            
        # ensure that ds is a Dataset object
        
        if not isinstance(ds, Dataset):
            ds = Dataset.from_dict(ds)
            
        print(ds)
            
        ds = ds.map(global_mmlu_pilot.construct_prompt, fn_kwargs={"language": language, "subjects": subjects, "cot": True})
        
    else:
        ds = load_dataset("json", data_files=requests_load_path, )["train"]
    
    # build requests, save locally, and upload to cloud
    requests = []
    
    config = {"temperature": temp,
            "topP": top_p,
            "maxOutputTokens": max_toks,}
    
    if top_k is not None:
        config["topK"] = top_k
            
    for i in tqdm.tqdm(range(len(ds))):
        requests.append(build_request(ds[i], config))
    
    with open(requests_save_path, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")
    
    # get responses and save to file
    client = genai.Client(http_options=HttpOptions(api_version="v1"))
    
    # Normalize output_uri and construct bucket + object path robustly
    out = output_uri.rstrip("/")
    if out.startswith("gs://"):
        gcs_path = out[len("gs://"):]
    else:
        # If user passed bucket/path without gs://, accept it but warn
        gcs_path = out

    parts = gcs_path.split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""
    destination_blob = f"{prefix}/requests.jsonl" if prefix else "requests.jsonl"

    # upload requests.jsonl to the bucket at the computed destination
    upload_blob(bucket_name=bucket,
                source_file_name=requests_save_path,
                destination_blob_name=destination_blob)

    # pass a proper gs:// URI to genai
    src_uri = f"gs://{bucket}/{destination_blob}"

    job = client.batches.create(model="gemini-2.5-flash",
                                src=src_uri,
                                config=CreateBatchJobConfig(dest=output_uri),
                                )
        
    print(f"Job name: {job.name}")
    print(f"Job state: {job.state}")
    
    completed_states = {
                            JobState.JOB_STATE_SUCCEEDED,
                            JobState.JOB_STATE_FAILED,
                            JobState.JOB_STATE_CANCELLED,
                            JobState.JOB_STATE_PAUSED,
                        }
    
    while job.state not in completed_states:
        time.sleep(30)
        
        job = client.batches.get(name=job.name)
        
        print(f"Job state: {job.state}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini MMLU Evaluation Script")
    parser.add_argument("--language", type=str, required=True, help="Language for evaluation")
    parser.add_argument("--requests_save_path", type=str, required=False, help="Path to save Gemini requests")
    parser.add_argument("--requests_load_path", type=str, required=False, help="Path to load Gemini requests from")
    parser.add_argument("--output_uri", type=str, required=True, help="Output URI for Gemini responses")
    parser.add_argument("--temp", type=float, required=True, help="Temperature for generation")
    parser.add_argument("--top_p", type=float, required=True, help="Top-p for generation")
    parser.add_argument("--top_k", type=int, required=False, help="Top-k for generation")
    parser.add_argument("--max_toks", type=int, required=True, help="Max tokens for generation")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()
    
    main(language=args.language, requests_save_path=args.requests_save_path, requests_load_path=args.requests_load_path,
         output_uri=args.output_uri, temp=args.temp, top_p=args.top_p, top_k=args.top_k, max_toks=args.max_toks,
         debug=args.debug)