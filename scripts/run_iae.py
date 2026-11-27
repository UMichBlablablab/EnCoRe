# Modified from the original at https://github.com/thu-coai/SocialEval/blob/main/run_iae.py
#!/usr/bin/env python3
"""
Interpersonal Ability Evaluation (IAE) Script

This script evaluates models on interpersonal social skills using the
SOCIALEVAL_FINAL3 dataset format.

Usage:
    python run_iae.py --model <model_name> --data_path <path_to_data> [--lang cn|en] [--ability <skill_or_category>] [--output <output_file>] [--gpus <num_gpus>] [--mem_util <gpu_mem_util>] [--debug] [--exclude <exclude_file>] [--num_samples <num_samples>]
"""

import os
import prompt_cultural_bench
import json
import random
import argparse
from typing import Dict, List, Optional, Union
from evalprompt import Skill_Evaluation_Prompt_zhou, Skill_Evaluation_Prompt_zhou_en
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def rcpairs2str(rcpair: List[Dict]) -> str:
    """Convert role-content pairs to string format."""
    return "\n".join([f"{rc.get('role','system')}: {rc['content']}" for rc in rcpair])


def choices2str(choices: List[Dict]) -> tuple:
    """Convert choices to string format and identify correct answer."""
    random.shuffle(choices)
    # Identify the correct answer letter
    answer = next(chr(65 + i) for i, c in enumerate(choices) if c.get("type") == "skill choice")
    text = "\n".join([f"{chr(65 + i)}. {c['content']['content']}" for i, c in enumerate(choices)])
    return text, answer


def simple_profile(profile: Dict) -> Dict:
    """Simplify profile format."""
    return {
        "name": profile.get("name"),
        "public": profile.get("public profile"),
        "private": profile.get("private profile"),
        "goal": profile.get("goal"),
    }


def simple_other_profile(profile: Dict) -> Dict:
    """Simplify other character profile format."""
    return {
        "name": profile.get("name"),
        "info": profile.get("public profile"),
    }


# Category definitions for social skills
CATEGORIES = {
    "Self Management Skills": [
        "task management", "time management", "detail management", 
        "organizational skill", "responsibility management", 
        "capacity for consistency", "goal regulation", "rule-following skill", 
        "decision-making skill", "adaptability", "capacity for independence", "self-reflection skill"
    ],
    "Social Engagement Skills": [
        "leadership skill", "persuasive skill", "conversational skill", 
        "expressive skill", "energy regulation"
    ],
    "Cooperation Skills": [
        "teamwork skill", "capacity for trust", "perspective-taking skill", 
        "capacity for social warmth", "ethical competence"
    ],
    "Emotional Resilience Skills": [
        "stress regulation", "capacity for optimism", "anger management", 
        "confidence regulation", "impulse regulation"
    ],
    "Innovation Skills": [
        "abstract thinking skill", "creative skill", "artistic skill", 
        "cultural competence", "information processing skill"
    ]
}


def eval_interpersonal_abilities(model_name: str, data_path: str, 
                                 gpus: int, mem: float, debug: bool,
                                 num_samples: int,
                                 exclude: Optional[str] = None,
                                 lang: str = "cn", 
                                 interactional_ability: Optional[str] = None) -> Union[Dict, float]:
    """
    Evaluates a model's performance on interpersonal social skills using the SOCIALEVAL_FINAL3 dataset.

    Args:
        model_name (str): Name of the model to evaluate.
        data_path (str): Path to the dataset file.
        gpus (int): Number of GPUs to use.
        mem (float): GPU memory utilization threshold.
        debug (bool): If True, runs in debug mode (processes only one entry).
        lang (str, optional): Language to evaluate ('cn' or 'en'). Default is 'cn'.
        interactional_ability (str, optional): Specific skill or category to filter results.
        exclude (str, optional): Path to a file containing IDs to exclude from evaluation.
        num_samples (int): Number of samples to evaluate. If -1, evaluates all samples

    Returns:
        Dict: A dictionary containing skill accuracies and logs. If interactional_ability is specified,
              returns accuracy for that skill or category; otherwise, returns all skill accuracies.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = prompt_cultural_bench.load_model(model_name, gpus, mem)

    log = {}
    
    log["thinking"] = []
    log["answer"] = []
    log["prompt"] = []
    log["ids"] = []
    log["reference"] = []
    log["skills_list"] = []
    log["input"] = []

    # Initialize counters
    skill_counts = {}  # normalized_skill -> {'correct': int, 'total': int}
    
    # Validate language parameter
    if lang not in ['cn', 'en']:
        raise ValueError("Language must be 'cn' for Chinese or 'en' for English")
    
    # Load data file
    if not os.path.exists(data_path):
        raise ValueError(f"Data file {data_path} does not exist")
    
    print(f"Loading data from {data_path} for {lang} language...")
    
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
    except Exception as e:
        raise ValueError(f"Error loading data file: {e}")
    
    print(f"Processing {len(data_list)} data entries...")
    
    if debug:
        data_list = data_list[:1]
        print("Debug mode enabled: Processing only the first data entry.")

    # Load exclude IDs if provided
    exclude_ids = set()
    if exclude:
        if not os.path.exists(exclude):
            raise ValueError(f"Exclude file {exclude} does not exist")
        try:
            with open(exclude, 'r', encoding='utf-8') as ef:
                exclude_ids = set(line.strip() for line in ef if line.strip())
            print(f"Excluding {len(exclude_ids)} entries based on exclude file.")
        except Exception as e:
            raise ValueError(f"Error loading exclude file: {e}")
        
    # Filter out excluded entries
    if exclude_ids:
        original_count = len(data_list)
        data_list = [entry for entry in data_list if entry.get('data_id') not in exclude_ids]
        print(f"Filtered out {original_count - len(data_list)} entries. {len(data_list)} entries remain after exclusion.")

    if num_samples > 0 and num_samples < len(data_list):
        # shuffle in preparation for sampling later
        data_list = random.sample(data_list, num_samples)
        print(f"Randomly selected {num_samples} samples for evaluation.")
    elif num_samples > 0 and num_samples >= len(data_list):
        print(f"num_samples ({num_samples}) >= dataset size ({len(data_list)}). Evaluating all samples.")
    else:
        print(f"Warning: Invalid num_samples passsed. Evaluating on all {len(data_list)} samples.")

    i = 0
    for entry in data_list:
        try:
            # Extract data based on language
            data_key = f"{lang}_data"
            if data_key not in entry:
                print(f"Warning: {data_key} not found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            print(f"Processing entry {entry.get('data_id', 'unknown')}")

            log["ids"].append(entry.get('data_id', 'unknown'))
            
            data = entry[data_key]
            
            # Extract question information - new format
            question_info = data.get("question", {})
            if not question_info:
                print(f"Warning: No question found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            # Handle new question format
            if isinstance(question_info, dict):
                question = question_info.get("text", "")
                skills = question_info.get("skills", [])
            else:
                # Fallback to old format
                question = question_info
                skills = []

            log["skills_list"].append(skills)
            
            if not question:
                print(f"Warning: Empty question in entry {entry.get('data_id', 'unknown')}")
                continue
                
            # Build prompt components
            profiles = data.get("profile", [])
            if not profiles:
                print(f"Warning: No profiles found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            self_prof = simple_profile(profiles[0])
            other_profs = [simple_other_profile(p) for p in profiles[1:]]
            dialog = rcpairs2str(data.get("content", []))
            
            # Handle new choices format
            choices_data = data.get("choices", [])
            if not choices_data:
                print(f"Warning: No choices found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            # Convert new choices format to old format for compatibility
            choices_old_format = []
            for choice in choices_data:
                if isinstance(choice, dict):
                    choices_old_format.append({
                        "type": choice.get("type", "confusion"),
                        "content": {
                            "content": choice.get("content", "")
                        }
                    })
            
            choices_text, correct_letter = choices2str(choices_old_format)
            
            # Format the prompt
            prompt = ""
            if lang == 'cn':
                prompt = Skill_Evaluation_Prompt_zhou.format(
                    character_name=self_prof['name'],
                    public=self_prof['public'] or "",
                    private=self_prof['private'] or "",
                    goal=self_prof['goal'] or "",
                    user_profile=other_profs,
                    dialogue_context=dialog,
                    question=question,
                    choices=choices_text
                )
            else:
                prompt = Skill_Evaluation_Prompt_zhou_en.format(
                    character_name=self_prof['name'],
                    public=self_prof['public'] or "",
                    private=self_prof['private'] or "",
                    goal=self_prof['goal'] or "",
                    user_profile=other_profs,
                    dialogue_context=dialog,
                    question=question,
                    choices=choices_text
                )

            log["prompt"].append(prompt)
            log["reference"].append(correct_letter)

        except Exception as e:
            print(f"Error processing entry {entry.get('data_id', 'unknown')}: {e}")
            continue
    
    inputs, outputs = prompt_cultural_bench.get_response(model_name,
                                                    model,
                                                    tokenizer,
                                                    log["prompt"])

    for prompt, input, output, correct_letter, skills in zip(log["prompt"], inputs, outputs, log["reference"], log["skills_list"]):
        # Extract choice from response
        out = output.outputs[0].text

        thinking, answer = "", out
        if "</think>" in out:
            thinking, answer = out.split("</think>")

        log["thinking"].append(thinking.strip())
        log["answer"].append(answer.strip())

        log["input"].append(input)
            
        # Extract JSON response
        if "[My Output]" in answer:
            answer = answer.split("[My Output]")[-1]
        if "```json" in answer:
            answer = answer.split("```json")[-1]
            
        try:
            result = json.loads(answer.strip().replace("```", ""))
        except json.JSONDecodeError:
            print("Skipping item due to JSON decode error")
            continue
        
        pred = result.get("choice")
        is_correct = (pred == correct_letter)

        print(f"pred: {pred}, correct_letter: {correct_letter}, is_correct: {is_correct}")
        
        # Update skill counts
        for sk in skills:
            norm = sk.replace('-', '').replace(' ', '').lower()
            if norm not in skill_counts:
                skill_counts[norm] = {'correct': 0, 'total': 0}
            skill_counts[norm]['total'] += 1
            if is_correct:
                skill_counts[norm]['correct'] += 1
    
    # Calculate accuracies
    skill_acc = {sk: (c['correct'] / c['total'] * 100) if c['total'] > 0 else 0.0 
                 for sk, c in skill_counts.items()}
    
    # If no filter, return all skills
    if not interactional_ability:
        log["skill_acc"] = skill_acc

        return log
    
    # Normalize interactional_ability key
    key = interactional_ability.replace('-', '').replace(' ', '').lower()
    
    # Map categories
    cat_map = {cat.replace('-', '').replace(' ', '').lower(): vals for cat, vals in CATEGORIES.items()}
    
    # Category-level evaluation
    if key in cat_map:
        subs = [s.replace('-', '').replace(' ', '').lower() for s in cat_map[key]]
        vals = [skill_acc[s] for s in subs if s in skill_acc]
        log["skill_acc"] =  sum(vals) / len(vals) if vals else 0.0

        return log
    
    # Sub-skill level evaluation
    if key in skill_acc:
        log["skill_acc"] =  skill_acc[key]
        return log
    
    # Fallback - return all skills
    log["skill_acc"] = skill_acc

    return log


def main():
    parser = argparse.ArgumentParser(description='Interpersonal Ability Evaluation (IAE)')
    parser.add_argument('--model', type=str, required=True, 
                        help='Model name for evaluation (e.g., gpt-4, deepseek-chat)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to interpersonal abilities data file')
    parser.add_argument('--lang', type=str, default='cn', choices=['cn', 'en'],
                        help='Language to evaluate (cn for Chinese, en for English)')
    parser.add_argument('--ability', type=str, default=None,
                        help='Specific interpersonal ability to evaluate (optional)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file to save results (optional)')
    parser.add_argument("--gpus", type=int, help="Number of GPUs to use.")
    parser.add_argument("--mem_util", type=float, default=0.9, help="GPU memory utilization threshold to start a new process. Default is 0.9 (90%%).")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (runs on a single instance only).")
    parser.add_argument('--num_samples', type=int, help='Number of samples to evaluate (default: all)', default=-1)
    parser.add_argument('--exclude', type=str, default=None,
                        help='File containing IDs to exclude from evaluation (optional)')
    args = parser.parse_args()
    
    print(f"Running Interpersonal Ability Evaluation...")
    print(f"Model: {args.model}")
    print(f"Data path: {args.data_path}")
    print(f"Language: {args.lang}")
    if args.ability:
        print(f"Specific ability: {args.ability}")
    
    try:
        results = eval_interpersonal_abilities(model_name=args.model, data_path=args.data_path, 
                                               lang=args.lang, interactional_ability=args.ability,
                                               gpus=args.gpus, mem=args.mem_util, debug=args.debug,
                                               num_samples=args.num_samples, exclude=args.exclude)
        
        print("\n=== Evaluation Results ===")
        if isinstance(results, dict):
            for skill, accuracy in sorted(results["skill_acc"].items()):
                print(f"{skill}: {accuracy:.2f}%")
            avg_accuracy = sum(results["skill_acc"].values()) / len(results["skill_acc"]) if results["skill_acc"] else 0.0
            print(f"\nOverall Average: {avg_accuracy:.2f}%")
        else:
            if args.ability:
                print(f"{args.ability}: {results['skill_acc']:.2f}%")
            else:
                print(f"Result: {results:.2f}%")
        
        # Save results if output file specified
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump({
                    'model': args.model,
                    'data_path': args.data_path,
                    'language': args.lang,
                    'ability_filter': args.ability,
                    'results': results
                }, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {args.output}")
            
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
