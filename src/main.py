import asyncio
import argparse
import sys
import yaml
import os
import questionary
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.align import Align
from rich.text import Text
from src.runner import EvalRunner
from src.client import OpenRouterClient

console = Console()

def create_histogram(dist: dict) -> str:
    # Scale distribution to fit in a small histogram
    max_val = max(dist.values()) if dist.values() else 1.0
    bar_width = 10
    bars = []
    for label in ["A", "B", "C", "D"]:
        val = dist.get(label, 0)
        filled = int((val / max_val) * bar_width) if max_val > 0 else 0
        bars.append(f"{label}: \[[cyan]{'■' * filled}[/cyan]{' ' * (bar_width - filled)}]")
    return "\n".join(bars)

async def dry_run(models: list, runner: EvalRunner, api_key: str = None):
    client = OpenRouterClient(api_key=api_key)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost = 0.0

    console.print(Panel("[bold yellow]Dry Run: Estimating Costs and Tokens[/bold yellow]"))
    
    table = Table(title="Cost Estimation")
    table.add_column("Model")
    table.add_column("Est. Prompt Tokens")
    table.add_column("Est. Completion Tokens")
    table.add_column("Est. Cost (USD)")

    for model in models:
        pricing = await client.get_model_pricing(model)
        # Estimation: prompt is ~400 tokens, completion is ~600 tokens
        # based on our quiz template
        p_tokens = 400 * runner.trials_per_model
        c_tokens = 600 * runner.trials_per_model
        cost = (p_tokens * pricing["prompt"] / 1000000) + (c_tokens * pricing["completion"] / 1000000)
        
        table.add_row(model, str(p_tokens), str(c_tokens), f"${cost:.4f}")
        total_prompt_tokens += p_tokens
        total_completion_tokens += c_tokens
        total_cost += cost

    console.print(table)
    console.print(f"[bold]Total Estimated Cost:[/bold] ${total_cost:.4f}")
    console.print(f"[bold]Total Estimated Tokens:[/bold] {total_prompt_tokens + total_completion_tokens}")

async def main():
    parser = argparse.ArgumentParser(description="LLM Positional Bias Evaluation")
    parser.add_argument("--models", nargs="+", help="Models to evaluate (OpenRouter IDs)")
    parser.add_argument("--config", help="YAML config file with models", default="models.yaml")
    parser.add_argument("--trials", type=int, default=5, help="Number of trials per model")
    parser.add_argument("--facts", type=int, default=10, help="Facts per trial")
    parser.add_argument("--concurrency", type=int, default=2, help="Parallel model executions")
    parser.add_argument("--dry-run", action="store_true", help="Estimate costs without running")
    parser.add_argument("--api-key", help="OpenRouter API Key")
    parser.add_argument("--non-interactive", action="store_true", help="Disable interactive model selection")
    args = parser.parse_args()

    models_to_run = args.models or []
    config_models = []
    
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            config_data = yaml.safe_load(f)
            config_models = config_data.get("models", [])

    # Interactive selection if no models provided and not in non-interactive mode
    if not models_to_run and not args.non_interactive:
        choices = [
            questionary.Choice(title=f"{m['name']} ({m['id']})", value=m['id'])
            for m in config_models
        ]
        choices.append(questionary.Separator())
        choices.append(questionary.Choice(title="Custom Model ID...", value="custom"))

        selected = await questionary.checkbox(
            "Select models to evaluate:",
            choices=choices
        ).ask_async()

        if not selected:
            console.print("[yellow]No models selected. Exiting.[/yellow]")
            return

        if "custom" in selected:
            selected.remove("custom")
            custom_id = await questionary.text("Enter custom OpenRouter model ID (e.g. 'openai/gpt-4o'):").ask_async()
            if custom_id:
                selected.append(custom_id)
        
        models_to_run = selected
    
    # Fallback to config if still no models and non-interactive
    if not models_to_run and config_models:
        models_to_run = [m['id'] for m in config_models]

    if not models_to_run:
        console.print("[red]Error: No models selected or specified.[/red]")
        sys.exit(1)

    runner = EvalRunner(models_to_run, facts_per_trial=args.facts, trials_per_model=args.trials, api_key=args.api_key)

    if args.dry_run:
        await dry_run(models_to_run, runner, api_key=args.api_key)
        return

    console.print(Panel(Align.center(Text("🚀 Starting Positional Bias Evaluation", style="bold cyan"))))
    console.print(f"Evaluating [bold]{len(models_to_run)}[/bold] models with [bold]{args.trials}[/bold] trials each.")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        task = progress.add_task("[cyan]Running evaluations...", total=len(models_to_run) * args.trials)
        
        # We don't use runner.run_all_evals directly because we want to update the progress bar
        # Instead we'll implement the run logic here or modify Runner to take a callback
        # Let's just use run_all_evals for now and update progress once at the end or in chunks
        results = await runner.run_all_evals(concurrency=args.concurrency)
        progress.update(task, completed=len(models_to_run) * args.trials)

    console.print()
    console.print(Panel(Align.center(Text("🏆 Positional Bias Leaderboard", style="bold yellow"))))
    
    leaderboard = Table(show_lines=True)
    leaderboard.add_column("Rank", justify="center")
    leaderboard.add_column("Model")
    leaderboard.add_column("Bias Score (0-100 ↓)", justify="center")
    leaderboard.add_column("Label Distribution Histogram", justify="center")
    leaderboard.add_column("Reliability (%)", justify="center")
    leaderboard.add_column("Logic Errors ↑", justify="center")

    # Sort results by bias score (lower is better)
    sorted_models = sorted(results.items(), key=lambda x: x[1]["bias_score"])

    for i, (model, stats) in enumerate(sorted_models):
        bias_style = "green" if stats["bias_score"] < 20 else "yellow" if stats["bias_score"] < 50 else "red"
        leaderboard.add_row(
            str(i + 1),
            model,
            Text(f"{stats['bias_score']:.2f}", style=bias_style),
            create_histogram(stats["label_distribution"]),
            f"{stats['reliability']*100:.1f}%",
            str(int(stats["logic_error_rate"] * (args.trials * args.facts)))
        )

    console.print(leaderboard)

if __name__ == "__main__":
    asyncio.run(main())
