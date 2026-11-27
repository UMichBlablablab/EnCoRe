import html
import json
import re
import sys

def parse_jsonl(input_file):
    """
    Response will include JSON formatted as follows:
    ```json
        {
        "core_reasoning_language": "zh",
        "internal_monologue_language": "zh",
        "problem_deconstruction_language": "zh",
        "self_correction_language": "None",
        "external_knowledge_retrieval_language": "zh"
        }
        ```
    """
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
                    try:
                        pattern = r"```json\s*({[\s\S]*?})\s*```"
                        match = re.search(pattern, parts[0]["text"])
                        content = match.group(1) if match else parts[0]["text"]
                        content = json.loads(content)
                    except json.JSONDecodeError:
                        print("Error parsing content:", parts[0]["text"])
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
        f.write("<html><head><title>Language role annotations</title></head><body>\n")
        f.write("<h1>Language role annotations</h1>\n")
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
            try:
                core_reasoning_language = html.escape(content.get("core_reasoning_language", ""))
            except AttributeError:
                core_reasoning_language = ""
            try:
                internal_monologue_language = html.escape(content.get("internal_monologue_language", ""))
            except AttributeError:
                internal_monologue_language = ""
            try:
                problem_deconstruction_language = html.escape(content.get("problem_deconstruction_language", ""))
            except AttributeError:
                problem_deconstruction_language = ""
            try:
                self_correction_language = html.escape(content.get("self_correction_language", ""))
            except AttributeError:
                self_correction_language = ""
            try:
                external_knowledge_retrieval_language = html.escape(content.get("external_knowledge_retrieval_language", ""))
            except AttributeError:
                external_knowledge_retrieval_language = ""


            f.write(f"<div style='margin-bottom:2em;'>\n")
            f.write(f"<h2>Entry {idx+1}</h2>\n")
            f.write(f"<strong>ID:</strong><pre>{id}</pre>\n")
            f.write(f"<strong>Model:</strong><pre>{model}</pre>\n")
            f.write(f"<strong>Dataset:</strong><pre>{dataset}</pre>\n")
            f.write(f"<strong>Prompt Language:</strong><pre>{language}</pre>\n")
            f.write(f"<strong>core_reasoning_language:</strong><pre>{core_reasoning_language}</pre>\n")
            f.write(f"<strong>internal_monologue_language:</strong><pre>{internal_monologue_language}</pre>\n")
            f.write(f"<strong>problem_deconstruction_language:</strong><pre>{problem_deconstruction_language}</pre>\n")
            f.write(f"<strong>self_correction_language:</strong><pre>{self_correction_language}</pre>\n")
            f.write(f"<strong>external_knowledge_retrieval_language:</strong><pre>{external_knowledge_retrieval_language}</pre>\n")
            f.write(f"<strong>Request:</strong><pre>{request}</pre>\n")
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