import json
import random
from pathlib import Path
from typing import List, Dict

class FactProvider:
    def __init__(self, file_path: str = "data/facts.json"):
        self.file_path = Path(file_path)
        self.facts = self._load_facts()

    def _load_facts(self) -> List[Dict]:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Fact file not found at {self.file_path}")
        with open(self.file_path, "r") as f:
            return json.load(f)

    def get_random_sample(self, n: int = 10) -> List[Dict]:
        return random.sample(self.facts, min(n, len(self.facts)))
