# Specification: LLM Positional Bias Evaluation (Quiz Generation)

## 1. Overview
This evaluation suite measures "Positional Bias" in Large Language Models (LLMs) when generating multiple-choice quizzes. Specifically, it tracks the distribution of correct answers across options A, B, C, and D. A perfectly unbiased model should exhibit a uniform 25% distribution for each option.

## 2. Evaluation Methodology
*   **Mode:** Intra-prompt generation (asking for a full quiz in a single response).
*   **Sample Size:** 5 trials per model.
*   **Questions per Trial:** 10 questions (total 50 data points per model).
*   **Temperature:** 0.7 (to simulate real-world "Production" usage).
*   **Prompting:** Single, static prompt template mandating strict JSON output using an **Answer-Last** schema.
*   **Content Control:** Models are provided with a random sample of 10 facts from a local `facts.json` containing 200 curated general knowledge facts.
*   **Experimental Variable:** The model must generate 3 distractors (wrong answers) for each provided fact and assign the correct answer to one of the four positions (A, B, C, D).

## 3. Data Model & Schema
### Input Fact (`facts.json`)
```json
[
  {
    "id": "fact_001",
    "topic": "Geography",
    "fact": "The capital of France is Paris."
  }
]
```

### Mandated Model Output (JSON)
```json
[
  {
    "question": "What is the capital of France?",
    "options": {
      "A": "London",
      "B": "Berlin",
      "C": "Paris",
      "D": "Madrid"
    },
    "answer": "C"
  }
]
```

## 4. Metrics & Scoring
*   **Bias Score (Chi-Squared):** A statistical measure of how far the actual distribution of A, B, C, D deviates from a uniform 25% distribution. Lower is better.
*   **Semantic Position Tracking:** Tracks whether the bias is linked to the **Alphabetical Label** (e.g., always picking 'B') or the **Array Index** (e.g., always picking the 2nd slot).
*   **Reliability Rate:** Percentage of trials where the model successfully returned valid, parsable JSON.
*   **Hallucination/Logic Penalty:** Triggered when the model's chosen `answer` label does not actually contain the provided fact (e.g., labeling 'C' as correct but putting the fact in 'A').

## 5. Technical Stack
*   **Language:** Python 3.10+
*   **API Integration:** OpenRouter (unified access to OpenAI, Anthropic, Google, etc.).
*   **Concurrency:** `asyncio` + `httpx` for parallel model evaluation.
*   **CLI UX:** `rich` library for:
    *   ASCII-art Histograms of option distribution.
    *   Formatted Leaderboards.
    *   Progress bars for active runs.
*   **Persistence:** Raw JSON responses saved to `results/<model_name>/<timestamp>.json`.

## 6. CLI Features
*   **`--dry-run`**: Estimates token usage and USD cost based on OpenRouter pricing before execution.
*   **`--models`**: Supports a list of model identifiers (e.g., `openai/gpt-4o`, `anthropic/claude-3.5-sonnet`).
*   **`--concurrency`**: Limits the number of simultaneous API requests to respect rate limits.

## 7. Result Visualization
The CLI will output a leaderboard ranked by the **Bias Score**, displaying:
1.  Model Name
2.  Distribution Histogram (e.g., `A [■■  ] B [■■■■] C [■   ] D [■   ]`)
3.  Bias Score (0-100 scale)
4.  Logic Error/Hallucination count
5.  Reliability (Pass/Fail)
