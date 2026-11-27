import argparse
import json
from pathlib import Path

def concat_jsonl(input_list_file, output_file=None, full_path=False):
    """
    Concatenate multiple JSONL files listed in a text file and add a 'source_file' field to each line.

    Args:
        input_list_file: Path to a text file containing JSONL file paths (one per line)
        output_file: Optional output file path. If None, prints to stdout
        full_path: If True, stamp the full input path into 'source_file' instead of just
            the basename. Useful when multiple listed files share a basename (e.g. several
            Global PIQA conditions each named csw-outputs-global-piqa-nonparallel.jsonl)
            and need to remain distinguishable downstream.
    """
    output = open(output_file, 'w') if output_file is not None else None

    try:
        with open(input_list_file, 'r') as list_file:
            for file_path in list_file:
                file_path = file_path.strip()
                if file_path:
                    file_name = file_path if full_path else Path(file_path).name

                    with open(file_path, 'r') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                data = json.loads(line)
                                data['source_file'] = file_name
                                out_line = json.dumps(data) + '\n'
                                if output is not None:
                                    output.write(out_line)
                                else:
                                    print(out_line, end='')
    finally:
        if output is not None:
            output.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("input_list_file", type=str, help="Path to a text file containing JSONL file paths (one per line)")
    parser.add_argument("--output", type=str, default=None, help="Output file path. If omitted, prints to stdout")
    parser.add_argument("--full-path", action="store_true", help="Stamp the full input path into 'source_file' instead of just the basename")
    args = parser.parse_args()

    concat_jsonl(args.input_list_file, args.output, args.full_path)
