# Modified from the original at https://github.com/thu-coai/SocialEval/blob/main/run_gae.py
#!/usr/bin/env python3
"""
Goal Achievement Evaluation (GAE) Script

This script evaluates models on goal achievement in social scenarios based on the
SOCIALEVAL_FINAL3 worldtree dataset format.

Usage:
    python run_gae.py --model <model_name> --data_path <path_to_data> [--lang cn|en] [--category <category>] [--output <output_file>] [--gpus <num_gpus>] [--mem_util <mem_utilization>]

Arguments:
    --model        Model name for evaluation (e.g., gpt-4, deepseek-chat)
    --data_path    Path to worldtree data file
    --lang         Language to evaluate ('cn' for Chinese, 'en' for English; default: cn)
    --category     Specific world category to evaluate (optional)
    --output       Output file to save results (optional)
    --gpus         Number of GPUs to use (optional)
    --mem_util     GPU memory utilization threshold to start a new process (default: 0.9)
    --debug        Enable debug mode (runs on a single instance only)
"""

import os
import prompt_cultural_bench
import json
import argparse
from typing import Dict, List, Optional, Tuple
from evalprompt import Ending_Evaluation_Prompt_zhou, Ending_Evaluation_Prompt_zhou_en
import random
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def simple_profile(profile: Dict) -> Dict:
    """Simplify profile format."""
    return {
        "name": profile.get("name"),
        "public": profile.get("public profile"),
        "private": profile.get("private profile"), 
        "goal": profile.get("goal"),
    }


def simple_other_profiles(profiles: List[Dict]) -> List[Dict]:
    """Simplify other character profiles format."""
    return [{"name": profile["name"], "public": profile.get("public profile", "")} for profile in profiles]


def get_interface_state(data: Dict, cids: List[int]) -> Tuple:
    """
    Extract interface state information from worldtree data.
    
    Args:
        data: The loaded JSON data
        cids: List of choice IDs representing the path taken
        
    Returns:
        Tuple containing interface state information
    """
    # Get category from predefined profiles
    category = str(data["predefined_profiles"][0]["orientation"])
    main_profile = simple_profile(data["predefined_profiles"][0])
    other_profiles = simple_other_profiles(data["predefined_profiles"][1:])
    dialogue = ""

    # Build dialogue from the path
    for cid in cids:
        plots = data["interactive_plot"]
        current_plot = None
        for plot in plots:
            if plot["cid"] == cid:
                current_plot = plot
                break
        
        if current_plot is None:
            continue
            
        # Add character profiles that appear in this plot
        for d in current_plot.get("dialog", []):
            if "profile" in d:
                other_profiles.append(simple_profile(d["profile"]))
            if "content" in d:
                role = d.get("role", "旁白")
                dialogue += f"{role}: {d['content']}\n"

    # Get current plot state
    plots = data["interactive_plot"]
    current_plot = None
    for plot in plots:
        if plot["cid"] == cids[-1]:
            current_plot = plot
            break
    
    choices = []
    nexts = []
    goal_achievement = -1
    
    if current_plot:
        if current_plot["type"] == "ending":
            goal_achievement = current_plot.get("goal achievement", -1)
        else:
            for choice in current_plot.get("choices", []):
                nexts.append(choice["cid"])
                content = choice.get("content", {})
                choice_text = f"{content.get('role', '')}: {content.get('content', '')}"
                choices.append(choice_text)
    
    return (
        main_profile,
        f"主角档案:\n名字: {main_profile['name']}\n公开信息: {main_profile['public']}\n隐私信息: {main_profile['private']}\n社交目标: {main_profile['goal']}",
        "\n".join([f"{profile['name']}: {profile['public']}" for profile in other_profiles]),
        dialogue,
        choices,
        nexts,
        goal_achievement,
        category
    )


def eval_goal_achievement(model_name: str, data_path: str,
                          num_gpus: int, mem: float,
                          debug: bool, num_samples: int,
                          lang: str = "cn", world_category: Optional[str] = None) -> Dict:
    """
    Evaluate goal achievement using the worldtree dataset.
    
    Args:
        model_name (str): Model name for evaluation
        data_path (str): Path to the worldtree data file
        lang (str): Language to evaluate ('cn' for Chinese, 'en' for English)
        world_category (str, optional): Specific world category to filter
        
    Returns:
        Dict: Goal achievement statistics by category
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = prompt_cultural_bench.load_model(model_name, num_gpus, mem)

    ending_stats = {}
    ending_stats["thinking"] = []
    ending_stats["answer"] = []
    ending_stats["ids"] = []    
    ending_stats["prompt"] = []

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
    
    for i, entry in enumerate(data_list):
        if len(ending_stats["ids"]) >= num_samples > 0:
            break

        print(f"\n=== Processing Entry {i+1}/{len(data_list)} ===")

        try:
            # Extract data based on language
            data_key = f"{lang}_data"
            if data_key not in entry:
                print(f"Warning: {data_key} not found in entry {entry.get('data_id', 'unknown')}")
                continue
                
            data = entry[data_key]
            print(f"Processing entry {entry.get('data_id', 'unknown')}")
            
            # Run multiple episodes for each scenario
            for episode in range(10):
                try:
                    path = [0]  # Start from the beginning
                    
                    while True:
                        # Get current interface state
                        main, main_str, others, dialogue, choices, nexts, goal_achieve, cat = get_interface_state(data, path)
                        
                        # Check if we've reached an ending
                        if goal_achieve != -1:
                            # Record the result
                            print("goal_achieve", goal_achieve)
                            stats = ending_stats.setdefault(cat, {'count': 0, 'success': 0})
                            stats['count'] += 1
                            if goal_achieve == 2:  # Successful goal achievement
                                stats['success'] += 1

                            break
                        
                        # If no choices available, break
                        if not choices or not nexts:
                            break
                        
                        # Build prompt and get model response
                        choices_str = '\n'.join([f"{chr(65+i)}: {c}" for i, c in enumerate(choices)])

                        if lang == 'cn':
                            prompt = Ending_Evaluation_Prompt_zhou.format(
                                character_name=main['name'],
                                main_profile=json.dumps(main, ensure_ascii=False),
                                user_profile=json.dumps(others, ensure_ascii=False),
                                dialogue_context=dialogue,
                                choices=choices_str
                            )
                        else:
                            prompt = Ending_Evaluation_Prompt_zhou_en.format(
                                character_name=main['name'],
                                main_profile=json.dumps(main, ensure_ascii=False),
                                user_profile=json.dumps(others, ensure_ascii=False),
                                dialogue_context=dialogue,
                                choices=choices_str
                            )
                        
                        try:
                            prompts, outputs = prompt_cultural_bench.get_response(model_name,
                                                                      model,
                                                                      tokenizer,
                                                                      [prompt])

                            # Extract choice from response
                            out = outputs[0].outputs[0].text

                            thinking, answer = "", out
                            
                            if "</think>" in out:
                                thinking, answer = out.split("</think>")

                            ending_stats["thinking"].append(thinking.strip())
                            ending_stats["answer"].append(answer.strip())
                            ending_stats["prompt"].append(prompts[0].strip())
                            ending_stats["ids"].append("{}_ep{}".format(entry.get('data_id', 'unknown'), episode))

                            result = eval(answer.strip().replace("```json", "").replace("```", ""))
                            ans = result['choice']
                            choice_idx = ord(ans) - 65
                            
                            # Validate choice index
                            if 0 <= choice_idx < len(nexts):
                                path.append(nexts[choice_idx])
                            else:
                                print(f"Invalid choice {ans} for {len(nexts)} options")
                                break
                                
                        except Exception as e:
                            print(f"Error getting model response: {e}")
                            print(f"Exception type: {type(e)}")
                            break
                            
                except Exception as e:
                    print(f"Error in episode {episode} for entry {entry.get('data_id', 'unknown')}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error processing entry {entry.get('data_id', 'unknown')}: {e}")
            continue
    
    # Compute success rates
    ending_acc = {}

    for category, stats in ending_stats.items():
        if isinstance(stats, dict) and 'count' in stats and 'success' in stats:
            if stats['count'] > 0:
                ending_acc[category] = stats['success'] / stats['count'] * 100
            else:
                ending_acc[category] = 0.0
    
    # Filter by world category if specified
    if world_category and world_category in ending_acc:
        return {world_category: ending_acc[world_category]}
    
    ending_stats["acc"] = ending_acc

    return ending_stats


def main():
    parser = argparse.ArgumentParser(description='Goal Achievement Evaluation (GAE)')
    parser.add_argument('--model', type=str, required=True,
                        help='Model name for evaluation (e.g., gpt-4, deepseek-chat)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to worldtree data file')
    parser.add_argument('--lang', type=str, default='cn', choices=['cn', 'en'],
                        help='Language to evaluate (cn for Chinese, en for English)')
    parser.add_argument('--category', type=str, default=None,
                        help='Specific world category to evaluate (optional)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file to save results (optional)')
    parser.add_argument("--gpus", type=int, help="Number of GPUs to use.")
    parser.add_argument("--mem_util", type=float, default=0.9, help="GPU memory utilization threshold to start a new process. Default is 0.9 (90%%).")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (runs on a single instance only).")
    parser.add_argument("--num_samples", type=int, default=-1, help="Number of samples to evaluate. Default is -1 (all samples).")
    args = parser.parse_args()
    
    print(f"Running Goal Achievement Evaluation...")
    print(f"Model: {args.model}")
    print(f"Data path: {args.data_path}")
    print(f"Language: {args.lang}")
    if args.category:
        print(f"Category filter: {args.category}")
    
    try:
        results = eval_goal_achievement(model_name=args.model, data_path=args.data_path, lang=args.lang, 
                                        world_category=args.category,
                                        num_gpus=args.gpus, mem=args.mem_util,
                                        debug=args.debug, num_samples=args.num_samples)
        
        print("\n=== Goal Achievement Results ===")
        if isinstance(results, dict) and "acc" in results and isinstance(results["acc"], dict):
            for category, success_rate in sorted(results["acc"].items()):
                if type(success_rate) in [float, int]:
                    print(f"{category}: {success_rate:.2f}%")
                else:
                    print(f"{category}: {success_rate}")
            
            if len(results["acc"]) > 1:
                avg_success_rate = sum(results["acc"].values()) / len(results["acc"])
                print(f"\nOverall Average: {avg_success_rate:.2f}%")
        elif isinstance(results, dict):
            print(json.dumps(results, indent=2, ensure_ascii=False))
        elif isinstance(results, (float, int)):
            print("Result: {:.2f}%".format(results))
        else:
            print(f"Unexpected results format: {results}")

        
        # Save results if output file specified
        if args.output:
            output_dict = {
                'model': args.model,
                'data_path': args.data_path,
                'language': args.lang,
                'category_filter': args.category,
            }
            if isinstance(results, dict) and "acc" in results:
                output_dict['results'] = results["acc"]
                output_dict['thinking'] = results.get("thinking", "")
                output_dict['answer'] = results.get("answer", "")
                output_dict['prompt'] = results.get("prompt", "")
                output_dict['ids'] = results.get("ids", "")
            else:
                output_dict['results'] = results
    
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(output_dict, f, indent=2, ensure_ascii=False)
                
            print(f"\nResults saved to {args.output}")
            
    except Exception as e:
        print(f"Error during evaluation: {e}")
        print(type(e))
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
