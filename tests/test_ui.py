import pytest
from unittest.mock import MagicMock, AsyncMock
from src.main import dry_run, create_histogram
from src.runner import EvalRunner
from rich.panel import Panel

def test_create_histogram():

    # If all are equal, they all get full bars

    dist = {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0}

    hist = create_histogram(dist)

    assert "A: [##########]" in hist

    assert "C: [          ]" in hist



@pytest.mark.asyncio
async def test_dry_run_no_error():
    # Mock dependencies
    mock_runner = MagicMock(spec=EvalRunner)
    mock_runner.trials_per_model = 5
    
    # We need to mock OpenRouterClient within dry_run
    # Since dry_run creates its own client, we'll mock the class
    with MagicMock() as mock_client_class:
        mock_client = mock_client_class.return_value
        mock_client.get_model_pricing = AsyncMock(return_value={"prompt": 1.0, "completion": 2.0})
        
        # This test ensures no TypeErrors occur during the rich-heavy dry_run output
        # We need to patch src.main.OpenRouterClient
        import src.main
        original_client = src.main.OpenRouterClient
        src.main.OpenRouterClient = mock_client_class
        try:
            await dry_run(["test-model"], mock_runner, api_key="test")
        finally:
            src.main.OpenRouterClient = original_client
