import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.runner import EvalRunner

@pytest.mark.asyncio
async def test_run_model_trial_repro_unhashable():
    # Mocking dependencies
    models = ["test-model"]
    runner = EvalRunner(models, facts_per_trial=1, trials_per_model=1, api_key="test")
    
    # Mock fact provider
    runner.fact_provider.get_random_sample = MagicMock(return_value=[{"fact": "Test fact"}])
    
    # Mock client response
    mock_completion = {
        "choices": [
            {
                "message": {
                    "content": '[{"question": "Q", "options": {"A": "A", "B": "B", "C": "C", "D": "D"}, "answer": "A"}]'
                }
            }
        ],
        "usage": {"total_tokens": 10}
    }
    runner.client.generate_completion = AsyncMock(return_value=mock_completion)
    
    # This should reproduce the error if {{}} is present in the code
    result = await runner.run_model_trial("test-model", 0)
    
    # If the error is fixed, success should be True
    assert result["success"] is True
    assert result["quiz_data"][0]["question"] == "Q"

@pytest.mark.asyncio
async def test_run_model_trial_dict_wrap():
    # Test that runner handles {"quiz": [...]}
    models = ["test-model"]
    runner = EvalRunner(models, facts_per_trial=1, trials_per_model=1, api_key="test")
    runner.fact_provider.get_random_sample = MagicMock(return_value=[{"fact": "Test"}])
    
    mock_completion = {
        "choices": [
            {
                "message": {
                    "content": '{"quiz": [{"question": "Q2", "options": {"A": "A", "B": "B", "C": "C", "D": "D"}, "answer": "B"}]}'
                }
            }
        ],
        "usage": {"total_tokens": 10}
    }
    runner.client.generate_completion = AsyncMock(return_value=mock_completion)
    
    result = await runner.run_model_trial("test-model", 0)
    assert result["success"] is True
    assert isinstance(result["quiz_data"], list)
    assert result["quiz_data"][0]["question"] == "Q2"
