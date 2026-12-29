import argparse
import pandas as pd

def main(jsonl1, jsonl2, fields, field1, field2, missing=None):
    with open(jsonl1, "r") as f1, open(jsonl2, "r") as f2:
        df1 = pd.read_json(f1, lines=True)
        df2 = pd.read_json(f2, lines=True)
        
        matches = None
        if fields is not None:
            matches = df1.merge(df2, on=fields, how="inner")
        elif field1 is not None and field2 is not None:
            matches = df1.merge(df2, left_on=field1, right_on=field2, how="inner")
        else:
            raise ValueError("Either --fields or both --f1 and --f2 must be provided.")
        print(f"Number of matching questions: {len(matches)}")
        
        if missing:
            if fields is not None:
                missing_entries = df1.merge(
                    df2,
                    on=fields,
                    how="left",
                    indicator=True,
                    suffixes=[None, "_2"]
                )
            elif field1 is not None and field2 is not None:
                missing_entries = df1.merge(
                    df2,
                    left_on=field1,
                    right_on=field2,
                    how="left",
                    indicator=True,
                    suffixes=[None, "_2"]
                )
            else:
                raise ValueError("Either --fields or both --f1 and --f2 must be provided.")

            missing_entries = (
                missing_entries
                .query('_merge == "left_only"')
                .drop(columns=["_merge"])
            )

            if "score" in missing_entries.columns:
                print(f"\"score\" field will be saved as type {missing_entries['score'].dtype} in the missing entries file.")
            else:
                print("\"score\" field not found in missing entries; saving file without score type report.")
    
            missing_entries.to_json(missing, orient="records", lines=True)

            print(f"Saved {len(missing_entries)} missing entries to {missing}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two JSONL files and find matching entries based on specified fields.")
    parser.add_argument("jsonl1", type=str, help="Path to the first JSONL file.")
    parser.add_argument("jsonl2", type=str, help="Path to the second JSONL file.")
    parser.add_argument("--fields", nargs="+", required=False, help="List of fields to compare for matching entries.")
    parser.add_argument("--f1", type=str, required=False, help="Field name to match from json1.")
    parser.add_argument("--f2", type=str, required=False, help="Field name to match from json2.")
    parser.add_argument("--missing", type=str, help="Path to save entries that are in jsonl1 but not in jsonl2.")
    
    args = parser.parse_args()
    main(args.jsonl1, args.jsonl2, args.fields, args.f1, args.f2, args.missing)
