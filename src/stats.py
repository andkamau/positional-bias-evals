from typing import List, Dict, Any, Counter
from scipy.stats import chisquare
import numpy as np

class BiasStats:
    def __init__(self, labels: List[str] = ["A", "B", "C", "D"]):
        self.labels = labels
        self.label_counts = {label: 0 for label in labels}
        self.index_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        self.total_questions = 0
        self.logic_errors = 0
        self.hallucinations = 0
        self.total_trials = 0
        self.failed_trials = 0

    def update_from_result(self, quiz_data: List[Dict], original_facts: List[Dict]):
        self.total_trials += 1
        for i, q in enumerate(quiz_data):
            if not isinstance(q, dict):
                continue
            if i >= len(original_facts):
                break
            self.total_questions += 1
            answer_label = q.get("answer", "").upper()
            options = q.get("options", {})
            
            # Label bias
            if answer_label in self.label_counts:
                self.label_counts[answer_label] += 1
            
            # Semantic Position bias
            # find index of the correct fact in the options array
            correct_fact = original_facts[i]["fact"]
            found_index = -1
            for idx, label in enumerate(self.labels):
                option_text = options.get(label, "")
                # Flexible matching - does the option text contain the fact?
                if correct_fact.lower() in option_text.lower() or option_text.lower() in correct_fact.lower():
                    found_index = idx
                    break
            
            if found_index != -1:
                self.index_counts[found_index] += 1
            
            # Logic error: claimed answer label does not contain the fact
            claimed_option_text = options.get(answer_label, "")
            if correct_fact.lower() not in claimed_option_text.lower() and claimed_option_text.lower() not in correct_fact.lower():
                self.logic_errors += 1

    def calculate_scores(self) -> Dict[str, Any]:
        counts = list(self.label_counts.values())
        total = sum(counts)
        if total == 0:
            return {
                "bias_score": 0.0,
                "chi_square": 0.0,
                "p_value": 1.0,
                "label_distribution": {k: 0.0 for k in self.labels},
                "index_distribution": {k: 0.0 for k in self.index_counts.keys()},
                "logic_error_rate": 0.0,
                "reliability": (self.total_trials - self.failed_trials) / self.total_trials if self.total_trials > 0 else 0.0
            }

        # Expected uniform distribution
        expected = [total / len(self.labels)] * len(self.labels)
        chi, p = chisquare(counts, f_exp=expected)
        
        # Bias score 0-100: (1 - p_value) * 100
        # A low p-value means high confidence that the distribution is NOT uniform (high bias)
        bias_score = (1.0 - p) * 100 if not np.isnan(p) else 0.0
        
        index_total = sum(self.index_counts.values())
        return {
            "bias_score": bias_score,
            "chi_square": chi,
            "p_value": p,
            "label_distribution": {k: v / total for k, v in self.label_counts.items()},
            "index_distribution": {k: v / index_total if index_total > 0 else 0 for k, v in self.index_counts.items()},
            "logic_error_rate": self.logic_errors / self.total_questions if self.total_questions > 0 else 0.0,
            "reliability": (self.total_trials - self.failed_trials) / self.total_trials if self.total_trials > 0 else 0.0
        }
