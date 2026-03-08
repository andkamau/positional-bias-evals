import pytest
import argparse
from unittest.mock import MagicMock, AsyncMock, patch
from src.main import main

@pytest.mark.asyncio
async def test_main_execution_flow():
    # Mocking argparse.ArgumentParser.parse_args
    mock_args = argparse.Namespace(
        models=["test-model"],
        config="models.yaml",
        trials=1,
        facts=1,
        concurrency=1,
        dry_run=False,
        api_key="test-key",
        non_interactive=True
    )
    
    # Mocking EvalRunner and its results
    mock_results = {
        "test-model": {
            "bias_score": 10.0,
            "label_distribution": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
            "reliability": 1.0,
            "logic_error_rate": 0.0
        }
    }
    
    with patch("argparse.ArgumentParser.parse_args", return_value=mock_args), \
         patch("src.main.EvalRunner") as mock_runner_class, \
         patch("src.main.console.print") as mock_print:
        
        mock_runner = mock_runner_class.return_value
        mock_runner.run_all_evals = AsyncMock(return_value=mock_results)
        
        # This should now run without NameError or TypeError
        await main()
        
        mock_runner.run_all_evals.assert_called_once()
        # Verify the leaderboard was printed (final call is usually the table)
        assert mock_print.called

@pytest.mark.asyncio
async def test_main_dry_run_flow():
    mock_args = argparse.Namespace(
        models=["test-model"],
        config="models.yaml",
        trials=1,
        facts=1,
        concurrency=1,
        dry_run=True,
        api_key="test-key",
        non_interactive=True
    )
    
    with patch("argparse.ArgumentParser.parse_args", return_value=mock_args), \
         patch("src.main.dry_run", new_callable=AsyncMock) as mock_dry_run:
        
        await main()
        mock_dry_run.assert_called_once()

@pytest.mark.asyncio
async def test_main_with_failed_model():
    # Test that main() handles models that fail completely without KeyError
    mock_args = argparse.Namespace(
        models=["fail-model"],
        config="models.yaml",
        trials=1,
        facts=1,
        concurrency=1,
        dry_run=False,
        api_key="test-key",
        non_interactive=True
    )
    
    mock_results = {
        "fail-model": {
            "bias_score": 0.0,
            "label_distribution": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0},
            "reliability": 0.0,
            "logic_error_rate": 0.0
        }
    }
    
    with patch("argparse.ArgumentParser.parse_args", return_value=mock_args), \
         patch("src.main.EvalRunner") as mock_runner_class, \
         patch("src.main.console.print"):
        
        mock_runner = mock_runner_class.return_value
        mock_runner.run_all_evals = AsyncMock(return_value=mock_results)
        
        await main() # Should not raise KeyError
