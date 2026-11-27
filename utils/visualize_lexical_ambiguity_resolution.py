import html
import json
import re
import sys
import tqdm

def parse_jsonl(input_file):
    """
    Response will include JSON formatted as follows:
    ```json
        {{
        [<step_idx>: {{"ambiguous_language": "<language_code | None>",
                      "resolution_language": "<language_code | None>"}},
        <step_idx>: {{"ambiguous_language": "<language_code | None>",
                      "resolution_language": "<language_code | None>"}},
                      ...]
    }}
        ```
    """
    entries = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm.tqdm(f):
            data = json.loads(line)

            thinking = data.get("thinking", "")

            # Safely navigate nested dictionary
            response = data.get("response", {})
            candidates = response.get("candidates", [])
            content = {}
            if candidates and "content" in candidates[0]:
                parts = candidates[0]["content"].get("parts", [])
                if parts:
                    content_str = ""
                    try:
                        pattern = r"```json\s*([\s\S]*?)\s*```"
                        match = re.search(pattern, parts[0]["text"])
                        if match:
                            content_str = match.group(1).strip()
                        else:
                            content_str = parts[0]["text"].strip()
                        # Robust: ensure all unquoted keys (numeric or string) are quoted for valid JSON, but do not double-quote
                        content_str = re.sub(
                            r'(?m)(^|[,{]\s*)([a-zA-Z0-9_]+)(\s*):',
                            lambda m: f'{m.group(1)}"{m.group(2)}"{m.group(3)}:' if not m.group(2).startswith('"') else m.group(0),
                            content_str
                        )
                        content = json.loads(content_str)
                    except json.JSONDecodeError:
                        print("Error parsing content:", content_str)
                        content = {}

            request = data.get("request", {})
            request = request["contents"][0]["parts"]["text"]

            model = data.get("model", "")
            dataset = data.get("dataset", "")
            language = data.get("language", "")
            prompt = data.get("prompt", "")
            id = data.get("id", "")
            ref = data.get("reference", "")
            answer = data.get("answer", "")

            entries.append((thinking, content, model, dataset, language, prompt, request, id, ref, answer))
    return entries

def generate_html(entries, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("<html><head><title>Lexical ambiguity resolution annotations</title>"
                "<style>body{font-family:sans-serif;}pre{background:#f8f8f8;padding:0.5em;border-radius:4px;}details{margin-bottom:1em;}</style>"
                "</head><body>\n")
        f.write("<h1>Lexical ambiguity resolution annotations</h1>\n")
        for idx, (thinking, content, model, dataset, language, prompt, request, id, ref, answer) in enumerate(entries):
            model = html.escape(model)
            dataset = html.escape(dataset)
            language = html.escape(language)
            prompt = html.escape(prompt)
            thinking = html.escape(thinking)
            id = html.escape(id)
            ref = html.escape(ref[:300] + ("..." if len(ref) > 300 else ""))
            answer = html.escape(answer[:300] + ("..." if len(answer) > 300 else ""))

            # Only keep the first 300 chars of request for speed
            request = html.escape(request)
            reasoning_steps = [html.escape(step) for step in request.split("```")[1].split("\n")] if "```" in request else []
            f.write("<details>\n")
            f.write(f"<summary><strong>Entry {idx+1} (ID: {id})</strong></summary>\n")
            f.write(f"<div style='margin-bottom:2em;'>\n")
            f.write(f"<strong>ID:</strong><pre>{id}</pre>\n")
            f.write(f"<strong>Model:</strong><pre>{model}</pre>\n")
            f.write(f"<strong>Dataset:</strong><pre>{dataset}</pre>\n")
            f.write(f"<strong>Prompt Language:</strong><pre>{language}</pre>\n")

            for step in content:
                ambiguous_language = html.escape(str(content[step].get("ambiguous_language") or "None"))
                resolution_language = html.escape(str(content[step].get("resolution_language") or "None"))
                try:
                    if step.startswith("step_"):
                        step_idx = int(step.split("_")[-1])
                    else:
                        step_idx = int(step)
                    step_text = reasoning_steps[step_idx] if 0 <= step_idx < len(reasoning_steps) else "[Step text unavailable]"
                except Exception:
                    step_text = "[Step text unavailable]"
                f.write(f"<strong>Step {step}:</strong> <pre>Ambiguous Language: {ambiguous_language}, Resolution Language: {resolution_language}</pre>\n")
                f.write(f"<strong>Step text:</strong> <pre>{step_text}</pre>\n")
            f.write("</div>\n")
            f.write("</details>\n")
        f.write("</body></html>\n")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python script.py input.jsonl output.html")
        sys.exit(1)
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    entries = parse_jsonl(input_file)
    generate_html(entries, output_file)
    print(f"HTML page generated: {output_file}")