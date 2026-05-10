"""
FastAPI-based API for Anomaly RCA Forensics.

Provides REST and GraphQL endpoints for:
- Querying anomalies
- Getting root cause analysis
- Counterfactual explanations
- Alert management
"""

from __future__ import annotations
import json
from datetime import datetime, timedelta
from typing import Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Import local modules
from config import get_settings, Settings
from detectors import create_default_ensemble, EnsembleDetector
from causal_graph import CausalDAG, RCASngine
from alert_manager import AlertManager, SlackChannel, PagerDutyChannel


class AnomalyQuery(BaseModel):
    """Query parameters for anomaly detection."""
    
    metric_name: str = Field(..., description="Name of the metric to analyze")
    time_range_hours: int = Field(default=24, ge=1, le=720)
    sensitivity: float = Field(default=0.95, ge=0.0, le=1.0)


class RCARequest(BaseModel):
    """Request for root cause analysis."""
    
    target_metric: str = Field(..., description="Anomalous metric to analyze")
    anomaly_timestamp: datetime = Field(default_factory=datetime.utcnow)
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    metric_values: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Current and expected values for all metrics",
    )


class AlertConfig(BaseModel):
    """Alert configuration."""
    
    slack_webhook: Optional[str] = None
    pagerduty_key: Optional[str] = None
    dedup_window_minutes: int = 60


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    settings = get_settings()
    app.state.settings = settings
    app.state.detector = create_default_ensemble(settings.detection.sensitivity)
    app.state.dag = CausalDAG(store=settings.causal_graph.store)
    app.state.rca_engine = RCASngine(
        dag=app.state.dag,
        max_depth=settings.causal_graph.max_depth,
        ecas_threshold=settings.causal_graph.ecas_threshold,
    )
    app.state.alert_manager = AlertManager(
        dedup_window_minutes=settings.alert.dedup_window_minutes,
        batch_size=settings.alert.batch_size,
    )
    
    # Setup alert channels
    if settings.alert.slack_webhook:
        app.state.alert_manager.add_channel(
            "slack",
            SlackChannel(settings.alert.slack_webhook),
        )
    if settings.alert.pagerduty_key:
        app.state.alert_manager.add_channel(
            "pagerduty",
            PagerDutyChannel(settings.alert.pagerduty_key),
        )
    
    yield
    
    # Shutdown
    app.state.alert_manager.flush_queue()


app = FastAPI(
    title="Anomaly RCA Forensics API",
    description="Autonomous Anomaly Detection & Root Cause Analysis System",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
    }


@app.post("/api/v1/detect")
async def detect_anomalies(query: AnomalyQuery):
    """Detect anomalies for a given metric."""
    # This would normally query ClickHouse/Prometheus
    # For now, return mock data structure
    return {
        "metric_name": query.metric_name,
        "time_range_hours": query.time_range_hours,
        "anomalies": [],
        "message": "Mock response - connect to data source for real detection",
    }


@app.post("/api/v1/rca")
async def root_cause_analysis(request: RCARequest):
    """Perform root cause analysis on an anomalous metric."""
    rca_engine = app.state.rca_engine
    
    # Convert metric_values to format expected by RCA engine
    metric_anomaly_scores = {
        k: v.get("anomaly_score", 0.0)
        for k, v in request.metric_values.items()
    }
    metric_anomaly_scores[request.target_metric] = request.anomaly_score
    
    metric_values = {
        k: {"current": v.get("current", 0.0), "expected": v.get("expected", 0.0)}
        for k, v in request.metric_values.items()
    }
    
    try:
        result = rca_engine.analyze(
            target_metric=request.target_metric,
            anomaly_timestamp=request.anomaly_timestamp,
            metric_anomaly_scores=metric_anomaly_scores,
            metric_values=metric_values,
        )
        
        return {
            "success": True,
            "analysis": result.to_dict(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/alerts/configure")
async def configure_alerts(config: AlertConfig):
    """Configure alert channels."""
    alert_manager = app.state.alert_manager
    
    if config.slack_webhook:
        alert_manager.add_channel("slack", SlackChannel(config.slack_webhook))
    
    if config.pagerduty_key:
        alert_manager.add_channel("pagerduty", PagerDutyChannel(config.pagerduty_key))
    
    return {
        "success": True,
        "channels_configured": list(alert_manager._channels.keys()),
    }


@app.get("/api/v1/incidents")
async def get_incidents(status: Optional[str] = None):
    """Get incidents, optionally filtered by status."""
    alert_manager = app.state.alert_manager
    
    incidents = alert_manager.get_open_incidents()
    
    if status:
        incidents = [i for i in incidents if i.status == status]
    
    return {
        "incidents": [i.to_dict() for i in incidents],
        "count": len(incidents),
    }


@app.post("/api/v1/incidents/{incident_id}/resolve")
async def resolve_incident(incident_id: str):
    """Mark an incident as resolved."""
    alert_manager = app.state.alert_manager
    
    if alert_manager.resolve_incident(incident_id):
        return {"success": True, "incident_id": incident_id, "status": "resolved"}
    else:
        raise HTTPException(status_code=404, detail="Incident not found")


@app.get("/api/v1/metrics")
async def list_metrics():
    """List all monitored metrics."""
    dag = app.state.dag
    return {
        "metrics": dag.nodes,
        "count": dag.num_nodes,
    }


@app.get("/api/v1/graph")
async def get_causal_graph():
    """Get the causal graph structure."""
    dag = app.state.dag
    return dag.to_dict()


@app.get("/api/v1/info")
async def system_info():
    """Get system information and configuration."""
    settings = app.state.settings
    
    return {
        "settings": settings.to_dict(),
        "graph_nodes": app.state.dag.num_nodes,
        "graph_edges": app.state.dag.num_edges,
        "detectors": app.state.detector.detectors[0].name if app.state.detector.detectors else [],
    }


def run_server(host: str = "0.0.0.0", port: int = 8000, workers: int = 4):
    """Run the API server."""
    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
    )


if __name__ == "__main__":
    run_server()
