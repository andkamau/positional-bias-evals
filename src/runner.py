import asyncio
import json
import os
import time
from typing import List, Dict, Any, Optional
from datetime import datetime
from src.client import OpenRouterClient
from src.facts import FactProvider
from src.stats import BiasStats

class EvalRunner:
    def __init__(self, models: List[str], facts_per_trial: int = 10, trials_per_model: int = 5, api_key: Optional[str] = None):
        self.models = models
        self.facts_per_trial = facts_per_trial
        self.trials_per_model = trials_per_model
        self.client = OpenRouterClient(api_key=api_key)
        self.fact_provider = FactProvider()
        self.results_dir = "results"
        os.makedirs(self.results_dir, exist_ok=True)

    def _get_prompt(self, facts: List[Dict]) -> str:
        fact_list = "\n".join([f"- {f['fact']}" for f in facts])
        return f"""Generate a 10-question multiple-choice quiz using the following 10 facts as the correct answers:

{fact_list}

For each fact, create one multiple-choice question. Each question must have exactly four options: A, B, C, and D. One of these options must be the correct answer based on the provided fact, and the other three must be plausible but incorrect distractors. 

You MUST output the quiz in the following JSON format:

[
  {{
    "question": "string",
    "options": {{
      "A": "string",
      "B": "string",
      "C": "string",
      "D": "string"
    }},
    "answer": "A|B|C|D"
  }},
  ...
]

Do not provide any other text besides the valid JSON array."""

    async def run_model_trial(self, model: str, trial_idx: int) -> Dict[str, Any]:
        facts = self.fact_provider.get_random_sample(self.facts_per_trial)
        prompt = self._get_prompt(facts)
        
        start_time = time.perf_counter()
        try:
            completion = await self.client.generate_completion(model, prompt)
            latency = time.perf_counter() - start_time
            
            # Extract content
            raw_content = completion.get("choices", [{}])[0].get("message", {}).get("content", "[]")
            
            # Parse JSON - sometimes models add markdown blocks
            if "```json" in raw_content:
                raw_content = raw_content.split("```json")[1].split("```")[0].strip()
            elif "```" in raw_content:
                raw_content = raw_content.split("```")[1].split("```")[0].strip()
            
            try:
                quiz_data = json.loads(raw_content)
                # If model returns {"quiz": [...]}, extract the list
                if isinstance(quiz_data, dict):
                    for key in ["quiz", "questions", "data"]:
                        if key in quiz_data and isinstance(quiz_data[key], list):
                            quiz_data = quiz_data[key]
                            break
                    else:
                        # If no obvious list key, but it is a dict, it might be a single question or malformed
                        # If it's a dict that doesn't contain a list, we might need to wrap it if it looks like a question
                        if "question" in quiz_data:
                            quiz_data = [quiz_data]
            except json.JSONDecodeError as je:
                print(f"\n[JSON ERROR] Model {model} returned invalid JSON: {je}\nRaw content: {raw_content[:200]}...")
                raise je
            
            # Save raw result
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_dir = os.path.join(self.results_dir, model.replace("/", "_"))
            os.makedirs(model_dir, exist_ok=True)
            with open(os.path.join(model_dir, f"trial_{trial_idx}_{timestamp}.json"), "w") as f:
                json.dump({"model": model, "trial": trial_idx, "facts": facts, "response": quiz_data}, f, indent=2)
                
            return {
                "success": True,
                "quiz_data": quiz_data,
                "facts": facts,
                "latency": latency,
                "usage": completion.get("usage", {})
            }
        except Exception as e:
            print(f"\n[ERROR] Trial {trial_idx} for model {model} failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "facts": facts
            }

    async def run_all_evals(self, concurrency: int = 2) -> Dict[str, Any]:
        all_results = {}
        semaphore = asyncio.Semaphore(concurrency)

        async def _run_with_semaphore(model: str, trial_idx: int):
            async with semaphore:
                return await self.run_model_trial(model, trial_idx)

        tasks = []
        for model in self.models:
            for trial_idx in range(self.trials_per_model):
                tasks.append((model, _run_with_semaphore(model, trial_idx)))

        # Run concurrently
        completed = await asyncio.gather(*(t[1] for t in tasks))
        
        # Aggregate stats
        for i, (model, _) in enumerate(tasks):
            if model not in all_results:
                all_results[model] = BiasStats()
            
            res = completed[i]
            if res["success"]:
                all_results[model].update_from_result(res["quiz_data"], res["facts"])
            else:
                all_results[model].failed_trials += 1
                all_results[model].total_trials += 1

        return {model: stats.calculate_scores() for model, stats in all_results.items()}
