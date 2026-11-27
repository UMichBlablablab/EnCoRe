import html
import json
import re
import sys
import tqdm

def parse_jsonl(input_file):
    """
    Response will include JSON formatted as follows:
    {{
        [<step_idx>: [{{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                      {{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                        ...],
        <step_idx>: [{{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                      {{"original_term": "<original_term>",
                        "parenthetical_translation": "<parenthetical_translation>",
                        "source_language": "<language_code | None>",
                        "target_language": "<language_code | None>"}},
                        ...],
    }}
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
            content_parse_error = False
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
                        # Try to parse as JSON, else treat as empty dict
                        try:
                            content = json.loads(content_str)
                            if not isinstance(content, dict):
                                content = {}
                                content_parse_error = True
                        except json.JSONDecodeError:
                            # If it's a string like 'No Parenthetical Translation found', treat as empty
                            content = {}
                            content_parse_error = True
                    except Exception:
                        content = {}
                        content_parse_error = True

            request = data.get("request", {})
            request = request["contents"][0]["parts"]["text"]

            model = data.get("model", "")
            dataset = data.get("dataset", "")
            language = data.get("language", "")
            prompt = data.get("prompt", "")
            id = data.get("id", "")
            ref = data.get("reference", "")
            answer = data.get("answer", "")
            steps = data.get("formatted_steps", "").split("\n")

            entries.append((thinking, content, model, dataset, language, prompt, request, id, ref, answer, content_parse_error, steps))
    return entries

def generate_html(entries, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("<html><head><title>Parenthetical Translation Annotations</title>"
                "<style>body{font-family:sans-serif;}pre{background:#f8f8f8;padding:0.5em;border-radius:4px;}details{margin-bottom:1em;}</style>"
                "</head><body>\n")
        f.write("<h1>Parenthetical Translation Annotations</h1>\n")
        for idx, (thinking, content, model, dataset, language, prompt, request, id, ref, answer, content_parse_error, steps) in enumerate(entries):
            model = html.escape(model)
            dataset = html.escape(dataset)
            language = html.escape(language)
            prompt = html.escape(prompt)
            thinking = html.escape(thinking)
            id = html.escape(id)
            ref = html.escape(ref)
            answer = html.escape(answer)
            request = html.escape(request)

            f.write("<details>\n")
            f.write(f"<summary><strong>Entry {idx+1} (ID: {id})</strong></summary>\n")
            f.write(f"<div style='margin-bottom:2em;'>\n")
            f.write(f"<strong>ID:</strong><pre>{id}</pre>\n")
            f.write(f"<strong>Model:</strong><pre>{model}</pre>\n")
            f.write(f"<strong>Dataset:</strong><pre>{dataset}</pre>\n")
            f.write(f"<strong>Prompt Language:</strong><pre>{language}</pre>\n")

            if content_parse_error or not content:
                f.write("<pre>No parenthetical translations found or model output was not valid JSON.</pre>\n")
            else:
                # Only process keys that look like steps
                step_keys = [k for k in content if (k.startswith('step_') and k.split('_')[-1].isdigit()) or k.isdigit()]
                step_keys = sorted(step_keys, key=lambda x: int(x.split('_')[-1]) if x.startswith('step_') else int(x))
                for step in step_keys:
                    if step.startswith('step_'):
                        step_idx = int(step.split('_')[-1]) - 1
                    else:
                        step_idx = int(step) - 1
                    step_txt = html.escape(steps[step_idx]) if 0 <= step_idx < len(steps) else ""
                    translations = content[step]
                    f.write(f"<strong>Step {step}:</strong>\n")
                    if isinstance(translations, list) and translations:
                        for t in translations:
                            orig = html.escape(str(t.get("original_term") or ""))
                            paren = html.escape(str(t.get("parenthetical_translation") or ""))
                            src_lang = html.escape(str(t.get("source_language") or "None"))
                            tgt_lang = html.escape(str(t.get("target_language") or "None"))
                            f.write(f"<pre>Original: {orig} | Parenthetical: {paren} | Source: {src_lang} | Target: {tgt_lang}</pre>\n")
                            f.write(f"<pre>Step text: {step_txt}</pre>\n")
                    else:
                        f.write("<pre>No parenthetical translations found for this step.</pre>\n")
                # Optionally, display any non-step keys for debugging
                other_keys = [k for k in content if k not in step_keys]
                for k in other_keys:
                    v = html.escape(str(content[k]))
                    f.write(f"<pre>Other key: {k}: {v}</pre>\n")
            f.write(f"<strong>Answer:</strong><pre>{answer}</pre>\n")
            f.write(f"<strong>Reference:</strong><pre>{ref}</pre>\n")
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