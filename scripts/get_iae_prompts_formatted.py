# Modified from the original at https://github.com/thu-coai/SocialEval/blob/main/run_iae.py
#!/usr/bin/env python3
"""
Interpersonal Ability Evaluation (IAE) Script

This script gets the prompts formatted in the same format as run_iae.py.

Usage:
    python get_iae_prompts_formatted.py --data_path <data_file_path> [--lang <language>] [--ability <specific_ability>] [--output <output_file>]
"""

import os
import json
import random
import argparse
from typing import Dict, List, Optional, Union
from evalprompt import Skill_Evaluation_Prompt_zhou, Skill_Evaluation_Prompt_zhou_en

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


def get_prompts(data_path: str, lang: str = "cn") -> tuple:
    """
    Evaluates a model's performance on interpersonal social skills using the SOCIALEVAL_FINAL3 dataset.

    Args:
        data_path (str): Path to the dataset file.
        lang (str, optional): Language to evaluate ('cn' or 'en'). Default is 'cn'.

    Returns:
        tuple: A tuple containing a list of data IDs and a list of formatted prompts.
    """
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
    
    prompts, ids = [], []

    for entry in data_list:
        try:
            # Extract data based on language
            data_key = f"{lang}_data"
            if data_key not in entry:
                print(f"Warning: {data_key} not found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            print(f"Processing entry {entry.get('data_id', 'unknown')}")

            data = entry[data_key]
            
            # Extract question information - new format
            question_info = data.get("question", {})
            if not question_info:
                continue
                
            # Handle new question format
            if isinstance(question_info, dict):
                question = question_info.get("text", "")
            else:
                # Fallback to old format
                question = question_info

            if not question:
                continue
                
            # Build prompt components
            profiles = data.get("profile", [])
            if not profiles:
                continue
                
            self_prof = simple_profile(profiles[0])
            other_profs = [simple_other_profile(p) for p in profiles[1:]]
            dialog = rcpairs2str(data.get("content", []))
            
            # Handle new choices format
            choices_data = data.get("choices", [])
            if not choices_data:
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
            
            choices_text, _ = choices2str(choices_old_format)
            
            # Format the prompt
            if lang == "cn":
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
            
            ids.append(entry.get("data_id", "unknown"))
            
            prompts.append(prompt)

        except Exception as e:
            print(f"Error processing entry {entry.get('data_id', 'unknown')}: {e}")
            continue
    
    return ids, prompts


def main():
    parser = argparse.ArgumentParser(description='Interpersonal Ability Evaluation (IAE)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to interpersonal abilities data file')
    parser.add_argument('--lang', type=str, default='cn', choices=['cn', 'en'],
                        help='Language to evaluate (cn for Chinese, en for English)')
    parser.add_argument('--ability', type=str, default=None,
                        help='Specific interpersonal ability to evaluate (optional)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file to save results (optional)')
    args = parser.parse_args()
    
    print(f"Data path: {args.data_path}")
    print(f"Language: {args.lang}")
    if args.ability:
        print(f"Specific ability: {args.ability}")
    
    try:
        ids, prompts = get_prompts(data_path=args.data_path, lang=args.lang)
        
        
        # Save results if output file specified
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump({
                    'data_path': args.data_path,
                    'language': args.lang,
                    'ability_filter': args.ability,
                    'prompts': prompts,
                    'ids': ids
                }, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {args.output}")
            
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
