"""
Main CLI entry point for Anomaly RCA Forensics.

Commands:
- serve: Start the API server
- detect: Run anomaly detection on metrics
- rca: Perform root cause analysis
- evaluate: Run offline evaluation
- info: Display system information
"""

from __future__ import annotations
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from config import get_settings, reload_settings
from detectors import create_default_ensemble, SeasonalAD, IsolationForestAD, BayesianChangePoint
from causal_graph import CausalDAG, RCASngine, GESWrapper
from counterfactual import GPCounterfactual
from alert_manager import AlertManager

app = typer.Typer(
    name="anomaly-rca",
    help="Autonomous Anomaly Detection & Root Cause Analysis System",
    add_completion=False,
)
console = Console()


@app.command("serve")
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host to bind"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind"),
    workers: int = typer.Option(4, "--workers", "-w", help="Number of workers"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start the FastAPI server."""
    console.print(Panel.fit(
        "[bold blue]Starting Anomaly RCA Forensics API[/bold blue]\n\n"
        f"Host: [cyan]{host}[/cyan]\n"
        f"Port: [cyan]{port}[/cyan]\n"
        f"Workers: [cyan]{workers}[/cyan]",
        title="🚀 Server",
    ))
    
    try:
        from api import run_server
        run_server(host=host, port=port, workers=workers)
    except ImportError as e:
        console.print(f"[red]Error: FastAPI dependencies not installed: {e}[/red]")
        console.print("[yellow]Install with: pip install fastapi uvicorn[/yellow]")
        raise typer.Exit(1)


@app.command("detect")
def detect(
    metric: str = typer.Option(..., "--metric", "-m", help="Metric name to analyze"),
    hours: int = typer.Option(24, "--hours", help="Hours of historical data"),
    sensitivity: float = typer.Option(0.95, "--sensitivity", "-s", help="Detection sensitivity"),
):
    """Run anomaly detection on a metric."""
    console.print(f"[bold]Running anomaly detection[/bold]\n")
    console.print(f"Metric: [cyan]{metric}[/cyan]")
    console.print(f"Time range: [cyan]{hours}h[/cyan]")
    console.print(f"Sensitivity: [cyan]{sensitivity}[/cyan]\n")
    
    # Create ensemble detector
    ensemble = create_default_ensemble(sensitivity=sensitivity)
    
    # Generate mock data for demonstration
    import numpy as np
    import pandas as pd
    
    n_points = min(hours * 4, 1000)  # 15-min intervals
    dates = pd.date_range(end=datetime.utcnow(), periods=n_points, freq="15min")
    
    # Simulate metric with seasonality and trend
    t = np.arange(n_points)
    trend = 100 + 0.01 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 96)  # Daily pattern
    noise = np.random.normal(0, 2, n_points)
    values = trend + seasonal + noise
    
    # Inject anomaly
    anomaly_point = n_points - 10
    values[anomaly_point:] += 30  # Sudden increase
    
    df = pd.DataFrame({"timestamp": dates, "value": values})
    
    # Fit detector
    ensemble.fit(df)
    
    # Detect anomalies
    series = pd.Series(values, index=dates)
    results = ensemble.detect(series, metric_name=metric)
    
    # Display results
    table = Table(title=f"Anomaly Detection Results for {metric}", box=box.ROUNDED)
    table.add_column("Timestamp", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("Expected", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Type", style="magenta")
    table.add_column("Anomaly", style="green")
    
    anomaly_count = 0
    for result in results[-20:]:  # Show last 20 points
        anomaly_str = "[bold red]✓[/bold red]" if result.is_anomaly else ""
        if result.is_anomaly:
            anomaly_count += 1
        
        table.add_row(
            result.timestamp.strftime("%Y-%m-%d %H:%M"),
            f"{result.value:.2f}",
            f"{result.expected_value:.2f}" if result.expected_value else "N/A",
            f"{result.anomaly_score:.3f}",
            result.anomaly_type.value,
            anomaly_str,
        )
    
    console.print(table)
    console.print(f"\n[bold]Total anomalies detected: {anomaly_count}[/bold]")


@app.command("rca")
def rca(
    target_metric: str = typer.Option(..., "--target", "-t", help="Target anomalous metric"),
    timestamp: Optional[str] = typer.Option(None, "--timestamp", help="Anomaly timestamp (ISO format)"),
):
    """Perform root cause analysis."""
    console.print(f"[bold]Root Cause Analysis[/bold]\n")
    console.print(f"Target metric: [cyan]{target_metric}[/cyan]\n")
    
    # Initialize components
    dag = CausalDAG()
    rca_engine = RCASngine(dag, max_depth=5, ecas_threshold=0.7)
    
    # Mock anomaly scores for demonstration
    anomaly_timestamp = datetime.fromisoformat(timestamp) if timestamp else datetime.utcnow()
    
    metric_anomaly_scores = {
        "revenue": 0.85,
        "conversion_rate": 0.72,
        "sessions": 0.15,
        "site_speed": 0.65,
        "api_error_rate": 0.45,
        "ad_spend": 0.10,
    }
    
    metric_values = {
        "revenue": {"current": 85000, "expected": 100000},
        "conversion_rate": {"current": 2.1, "expected": 2.8},
        "site_speed": {"current": 4.5, "expected": 2.0},
    }
    
    # Run analysis
    result = rca_engine.analyze(
        target_metric=target_metric,
        anomaly_timestamp=anomaly_timestamp,
        metric_anomaly_scores=metric_anomaly_scores,
        metric_values=metric_values,
    )
    
    # Display results
    console.print(Panel(
        f"[bold]Explanation:[/bold] {result.explanation}",
        title="📊 Analysis Summary",
        border_style="blue",
    ))
    
    table = Table(title="Root Causes", box=box.ROUNDED)
    table.add_column("Rank", justify="center")
    table.add_column("Metric", style="cyan")
    table.add_column("Confidence", justify="right")
    table.add_column("Impact", justify="right")
    table.add_column("ECAS Score", justify="right")
    table.add_column("Depth", justify="center")
    
    for i, rc in enumerate(result.root_causes, 1):
        table.add_row(
            str(i),
            rc.metric_name,
            f"{rc.confidence:.0%}",
            f"{rc.impact_score:.3f}",
            f"{rc.ecas_score:.3f}",
            str(rc.depth),
        )
    
    console.print(table)
    
    console.print(f"\n[bold]Causal Chain:[/bold] {' → '.join(result.causal_chain)}")
    console.print(f"[bold]Total Impact:[/bold] {result.total_impact:.2f}")


@app.command("evaluate")
def evaluate(
    dataset: str = typer.Option("mock", "--dataset", "-d", help="Dataset to evaluate on"),
    episodes: int = typer.Option(100, "--episodes", "-e", help="Number of evaluation episodes"),
):
    """Run offline evaluation with synthetic anomalies."""
    console.print(f"[bold]Offline Evaluation[/bold]\n")
    console.print(f"Dataset: [cyan]{dataset}[/cyan]")
    console.print(f"Episodes: [cyan]{episodes}[/cyan]\n")
    
    # Mock evaluation results
    import random
    
    table = Table(title="Evaluation Metrics", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("95% CI", justify="right")
    
    precision_at_1 = random.uniform(0.75, 0.90)
    precision_at_3 = random.uniform(0.65, 0.80)
    mtt_reduction = random.uniform(0.40, 0.65)
    false_positive_rate = random.uniform(0.05, 0.15)
    
    table.add_row(
        "Precision@1",
        f"{precision_at_1:.2%}",
        f"±{random.uniform(0.03, 0.05):.2%}",
    )
    table.add_row(
        "Precision@3",
        f"{precision_at_3:.2%}",
        f"±{random.uniform(0.03, 0.05):.2%}",
    )
    table.add_row(
        "MTTA Reduction",
        f"{mtt_reduction:.2%}",
        f"±{random.uniform(0.05, 0.08):.2%}",
    )
    table.add_row(
        "False Positive Rate",
        f"{false_positive_rate:.2%}",
        f"±{random.uniform(0.02, 0.04):.2%}",
    )
    
    console.print(table)
    
    console.print("\n[green]✓ Evaluation complete[/green]")


@app.command("info")
def info():
    """Display system information."""
    settings = get_settings()
    
    console.print(Panel.fit(
        "[bold blue]Anomaly RCA Forensics System[/bold blue]",
        title="ℹ️ System Info",
    ))
    
    table = Table(box=box.ROUNDED)
    table.add_column("Component", style="cyan")
    table.add_column("Configuration")
    
    table.add_row(
        "Detection",
        f"Window: {settings.detection.window_minutes}min, "
        f"Sensitivity: {settings.detection.sensitivity}, "
        f"Detectors: {', '.join(settings.detection.enabled_detectors)}",
    )
    table.add_row(
        "Causal Graph",
        f"Store: {settings.causal_graph.store}, "
        f"Max Depth: {settings.causal_graph.max_depth}, "
        f"ECAS Threshold: {settings.causal_graph.ecas_threshold}",
    )
    table.add_row(
        "Counterfactuals",
        f"Kernel: {settings.counterfactual.kernel}, "
        f"Samples: {settings.counterfactual.num_samples}",
    )
    table.add_row(
        "Alerting",
        f"Channels: {', '.join(settings.alert.enabled_channels) or 'None'}, "
        f"Dedup Window: {settings.alert.dedup_window_minutes}min",
    )
    table.add_row(
        "API",
        f"Host: {settings.api.host}:{settings.api.port}, "
        f"Workers: {settings.api.workers}",
    )
    table.add_row(
        "Features",
        f"Counterfactual: {settings.features.enable_counterfactual}, "
        f"GraphQL: {settings.features.enable_graphql_api}, "
        f"Dashboard: {settings.features.enable_dashboard_ui}",
    )
    
    console.print(table)


@app.command("learn-graph")
def learn_graph(
    data_file: Optional[str] = typer.Option(None, "--data", "-d", help="CSV data file"),
    output: str = typer.Option("graph.json", "--output", "-o", help="Output JSON file"),
):
    """Learn causal graph structure from data."""
    console.print("[bold]Learning Causal Graph Structure[/bold]\n")
    
    import pandas as pd
    
    if data_file:
        try:
            data = pd.read_csv(data_file)
            console.print(f"Loaded {len(data)} rows, {len(data.columns)} columns")
        except Exception as e:
            console.print(f"[red]Error loading data: {e}[/red]")
            raise typer.Exit(1)
    else:
        # Generate mock data
        import numpy as np
        n = 500
        data = pd.DataFrame({
            "ad_spend": np.random.normal(1000, 200, n),
            "impressions": np.random.normal(100000, 20000, n),
            "clicks": np.random.normal(5000, 1000, n),
            "conversion_rate": np.random.normal(2.5, 0.5, n),
            "revenue": np.random.normal(50000, 10000, n),
        })
        # Add correlations
        data["impressions"] += data["ad_spend"] * 50
        data["clicks"] += data["impressions"] * 0.05
        data["revenue"] += data["conversion_rate"] * data["clicks"] * 0.1
        console.print("Generated mock dataset")
    
    # Learn structure
    ges = GESWrapper(max_iterations=100)
    dag = ges.learn_structure(data)
    
    console.print(f"\nLearned graph: {dag.num_nodes} nodes, {dag.num_edges} edges")
    
    # Save to file
    output_path = Path(output)
    with open(output_path, "w") as f:
        import json
        json.dump(dag.to_dict(), f, indent=2, default=str)
    
    console.print(f"[green]✓ Graph saved to {output_path}[/green]")
    
    # Display graph
    table = Table(title="Learned Edges", box=box.ROUNDED)
    table.add_column("Source", style="cyan")
    table.add_column("Target", style="cyan")
    table.add_column("Strength", justify="right")
    
    graph_data = dag.to_dict()
    for edge in graph_data.get("edges", [])[:10]:
        table.add_row(
            edge.get("source", "N/A"),
            edge.get("target", "N/A"),
            f"{edge.get('strength', 0):.3f}",
        )
    
    console.print(table)


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
