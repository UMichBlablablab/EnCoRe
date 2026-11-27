import html
import json
import sys

def parse_jsonl(input_file):
    entries = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            thinking = data.get("thinking", "")
            # Safely navigate nested dictionary
            response = data.get("response", {})
            candidates = response.get("candidates", [])
            content = {}
            if candidates and "content" in candidates[0]:
                parts = candidates[0]["content"].get("parts", [])
                if parts:
                    content = parts[0]

            request = data.get("request", {})
            contents = request.get("contents", [])
            if contents:
                request = contents[0]["parts"]["text"] if contents else {}

            model = data.get("model", "")
            dataset = data.get("dataset", "")
            language = data.get("language", "")
            prompt = data.get("prompt", "")
            thinking = data.get("thinking", "")
            id = data.get("id", "")
            ref = data.get("reference", "")
            answer = data.get("answer", "")

            entries.append((thinking, content, model, dataset, language, prompt, request, id, ref, answer))
    return entries

def generate_html(entries, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("<html><head><title>CSW Brainstorming Data</title></head><body>\n")
        for idx, (thinking, content, model, dataset, language, prompt, request, id, ref, answer) in enumerate(entries):
            model = html.escape(model)
            dataset = html.escape(dataset)
            language = html.escape(language)
            prompt = html.escape(prompt)
            thinking = html.escape(thinking)
            request = html.escape(request)
            id = html.escape(id)
            ref = html.escape(ref)
            answer = html.escape(answer)

            f.write(f"<div style='margin-bottom:2em;'>\n")
            f.write(f"<h2>Entry {idx+1}</h2>\n")
            f.write(f"<strong>Model:</strong><pre>{model}</pre>\n")
            f.write(f"<strong>Dataset:</strong><pre>{dataset}</pre>\n")
            f.write(f"<strong>Prompt Language:</strong><pre>{language}</pre>\n")
            f.write(f"<strong>ID:</strong><pre>{id}</pre>\n")
            f.write(f"<strong>Request:</strong><pre>{request}</pre>\n")
            f.write(f"<strong>Brainstormed criteria:</strong><pre>{json.dumps(content, indent=2)}</pre>\n")
            f.write(f"<strong>Answer:</strong><pre>{answer}</pre>\n")
            f.write(f"<strong>Reference:</strong><pre>{ref}</pre>\n")
            f.write("</div>\n")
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