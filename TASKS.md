# Tasks: LLM Positional Bias Evaluation

## Phase 1: Project Setup
- [x] Define Specification (`SPEC_POSITIONAL_BIAS.md`)
- [x] Initialize Project Structure
- [x] Create `requirements.txt`
- [x] Create `facts.json` (200 Curated Facts)
- [x] Setup `manage.sh` Standardized Script

## Phase 2: Core Implementation
- [x] Implement OpenRouter API Client (`src/client.py`)
- [x] Implement Fact Provider Logic (`src/facts.py`)
- [x] Implement Statistical Analysis (Chi-Squared, Semantic Position) (`src/stats.py`)
- [x] Implement Evaluation Runner (`src/runner.py`)

## Phase 3: CLI & UX
- [x] Implement `rich` Dashboard & Leaderboard (`src/cli.py` combined in `src/main.py`)
- [x] Implement `--dry-run` Mode
- [x] Implement Result Persistence (JSON)

## Phase 4: Finalization
- [x] Verification & Testing (Fixed Stats math, JSON parsing, and UI rendering)
- [ ] Git Initialization & Remote Setup
- [ ] Documentation Polish
