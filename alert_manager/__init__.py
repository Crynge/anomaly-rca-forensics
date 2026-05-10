"""
Alert Manager Module.

Handles alert deduplication, grouping, and multi-channel delivery.
Integrates with Slack, PagerDuty, and Microsoft Teams.
"""

from __future__ import annotations
import hashlib
import json
from datetime import datetime, timedelta
from typing import Any, Optional, Protocol
from dataclasses import dataclass, field
from enum import Enum
import warnings

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore


class AlertSeverity(Enum):
    """Alert severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Alert:
    """Represents an anomaly alert."""
    
    alert_id: str
    metric_name: str
    anomaly_timestamp: datetime
    severity: AlertSeverity
    anomaly_score: float
    root_cause_summary: str
    recommended_action: str
    affected_metrics: list[str] = field(default_factory=list)
    causal_chain: list[str] = field(default_factory=list)
    counterfactual_impact: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    acknowledged: bool = False
    resolved: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "alert_id": self.alert_id,
            "metric_name": self.metric_name,
            "anomaly_timestamp": self.anomaly_timestamp.isoformat(),
            "severity": self.severity.value,
            "anomaly_score": self.anomaly_score,
            "root_cause_summary": self.root_cause_summary,
            "recommended_action": self.recommended_action,
            "affected_metrics": self.affected_metrics,
            "causal_chain": self.causal_chain,
            "counterfactual_impact": self.counterfactual_impact,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "acknowledged": self.acknowledged,
            "resolved": self.resolved,
        }
    
    @staticmethod
    def generate_id(metric_name: str, timestamp: datetime) -> str:
        """Generate unique alert ID."""
        content = f"{metric_name}:{timestamp.isoformat()}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class Incident:
    """Groups related alerts into an incident."""
    
    incident_id: str
    alerts: list[Alert]
    primary_metric: str
    root_cause: str
    status: str  # open, investigating, resolved
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "incident_id": self.incident_id,
            "alerts": [a.to_dict() for a in self.alerts],
            "primary_metric": self.primary_metric,
            "root_cause": self.root_cause,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
    
    @staticmethod
    def generate_id(metrics: list[str], timestamp: datetime) -> str:
        """Generate unique incident ID."""
        content = f"{','.join(sorted(metrics))}:{timestamp.isoformat()[:16]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class AlertChannel(Protocol):
    """Protocol for alert channels."""
    
    def send(self, alert: Alert) -> bool:
        """Send alert to channel."""
        ...
    
    def send_incident(self, incident: Incident) -> bool:
        """Send incident to channel."""
        ...


class SlackChannel:
    """Slack alert channel."""
    
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
    
    def send(self, alert: Alert) -> bool:
        """Send alert to Slack."""
        if not HTTPX_AVAILABLE or httpx is None:
            warnings.warn("httpx not available, cannot send Slack alert")
            return False
        
        color_map = {
            AlertSeverity.LOW: "#36a64f",
            AlertSeverity.MEDIUM: "#ff9800",
            AlertSeverity.HIGH: "#f44336",
            AlertSeverity.CRITICAL: "#9c27b0",
        }
        
        payload = {
            "attachments": [
                {
                    "color": color_map.get(alert.severity, "#808080"),
                    "title": f"🚨 Anomaly Alert: {alert.metric_name}",
                    "fields": [
                        {"title": "Severity", "value": alert.severity.value.upper(), "short": True},
                        {"title": "Score", "value": f"{alert.anomaly_score:.2f}", "short": True},
                        {"title": "Root Cause", "value": alert.root_cause_summary, "short": False},
                        {"title": "Action", "value": alert.recommended_action, "short": False},
                    ],
                    "footer": f"Alert ID: {alert.alert_id}",
                    "ts": int(alert.anomaly_timestamp.timestamp()),
                }
            ]
        }
        
        try:
            response = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            return response.status_code == 200
        except Exception as e:
            warnings.warn(f"Failed to send Slack alert: {e}")
            return False
    
    def send_incident(self, incident: Incident) -> bool:
        """Send incident summary to Slack."""
        if not HTTPX_AVAILABLE or httpx is None:
            return False
        
        alert_count = len(incident.alerts)
        severity_counts = {}
        for alert in incident.alerts:
            severity_counts[alert.severity.value] = severity_counts.get(alert.severity.value, 0) + 1
        
        payload = {
            "attachments": [
                {
                    "color": "#f44336",
                    "title": f"📦 Incident Created: {incident.incident_id}",
                    "fields": [
                        {"title": "Primary Metric", "value": incident.primary_metric, "short": True},
                        {"title": "Alert Count", "value": str(alert_count), "short": True},
                        {"title": "Root Cause", "value": incident.root_cause, "short": False},
                        {"title": "Severity Breakdown", "value": str(severity_counts), "short": False},
                    ],
                    "footer": f"Status: {incident.status}",
                }
            ]
        }
        
        try:
            response = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            return response.status_code == 200
        except Exception:
            return False


class PagerDutyChannel:
    """PagerDuty alert channel."""
    
    def __init__(self, routing_key: str):
        self.routing_key = routing_key
        self.api_url = "https://events.pagerduty.com/v2/enqueue"
    
    def send(self, alert: Alert) -> bool:
        """Send alert to PagerDuty."""
        if not HTTPX_AVAILABLE or httpx is None:
            return False
        
        severity_map = {
            AlertSeverity.LOW: "info",
            AlertSeverity.MEDIUM: "warning",
            AlertSeverity.HIGH: "error",
            AlertSeverity.CRITICAL: "critical",
        }
        
        payload = {
            "routing_key": self.routing_key,
            "event_action": "trigger",
            "dedup_key": alert.alert_id,
            "payload": {
                "summary": f"Anomaly in {alert.metric_name}: {alert.root_cause_summary}",
                "severity": severity_map.get(alert.severity, "warning"),
                "source": "anomaly-rca-forensics",
                "component": alert.metric_name,
                "custom_details": alert.to_dict(),
            },
        }
        
        try:
            response = httpx.post(self.api_url, json=payload, timeout=10.0)
            return response.status_code == 202
        except Exception:
            return False
    
    def send_incident(self, incident: Incident) -> bool:
        """PagerDuty incidents are typically individual alerts."""
        # Send the most severe alert from the incident
        if not incident.alerts:
            return False
        
        most_severe = max(incident.alerts, key=lambda a: list(AlertSeverity).index(a.severity))
        return self.send(most_severe)


class TeamsChannel:
    """Microsoft Teams alert channel."""
    
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
    
    def send(self, alert: Alert) -> bool:
        """Send alert to Teams."""
        if not HTTPX_AVAILABLE or httpx is None:
            return False
        
        theme_color_map = {
            AlertSeverity.LOW: "00FF00",
            AlertSeverity.MEDIUM: "FFA500",
            AlertSeverity.HIGH: "FF0000",
            AlertSeverity.CRITICAL: "800080",
        }
        
        payload = {
            "@type": "MessageCard",
            "@context": "http://schema.org/extensions",
            "themeColor": theme_color_map.get(alert.severity, "808080"),
            "summary": f"Anomaly Alert: {alert.metric_name}",
            "sections": [
                {
                    "activityTitle": f"🚨 {alert.metric_name}",
                    "facts": [
                        {"name": "Severity", "value": alert.severity.value.upper()},
                        {"name": "Anomaly Score", "value": f"{alert.anomaly_score:.2f}"},
                        {"name": "Root Cause", "value": alert.root_cause_summary},
                        {"name": "Recommended Action", "value": alert.recommended_action},
                    ],
                }
            ],
        }
        
        try:
            response = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            return response.status_code == 200
        except Exception:
            return False
    
    def send_incident(self, incident: Incident) -> bool:
        """Send incident to Teams."""
        if not HTTPX_AVAILABLE or httpx is None:
            return False
        
        payload = {
            "@type": "MessageCard",
            "@context": "http://schema.org/extensions",
            "themeColor": "FF0000",
            "summary": f"Incident: {incident.incident_id}",
            "sections": [
                {
                    "activityTitle": f"📦 Incident Created",
                    "facts": [
                        {"name": "Incident ID", "value": incident.incident_id},
                        {"name": "Primary Metric", "value": incident.primary_metric},
                        {"name": "Alert Count", "value": str(len(incident.alerts))},
                        {"name": "Root Cause", "value": incident.root_cause},
                        {"name": "Status", "value": incident.status},
                    ],
                }
            ],
        }
        
        try:
            response = httpx.post(self.webhook_url, json=payload, timeout=10.0)
            return response.status_code == 200
        except Exception:
            return False


class AlertManager:
    """
    Manages alert lifecycle: creation, deduplication, grouping, and delivery.
    """
    
    def __init__(
        self,
        dedup_window_minutes: int = 60,
        batch_size: int = 10,
    ):
        self.dedup_window = timedelta(minutes=dedup_window_minutes)
        self.batch_size = batch_size
        self._channels: dict[str, AlertChannel] = {}
        self._recent_alerts: dict[str, datetime] = {}
        self._incidents: dict[str, Incident] = {}
        self._alert_queue: list[Alert] = []
    
    def add_channel(self, name: str, channel: AlertChannel) -> None:
        """Add an alert channel."""
        self._channels[name] = channel
    
    def create_alert(
        self,
        metric_name: str,
        anomaly_timestamp: datetime,
        anomaly_score: float,
        root_cause_summary: str,
        recommended_action: str,
        affected_metrics: Optional[list[str]] = None,
        causal_chain: Optional[list[str]] = None,
        counterfactual_impact: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[Alert]:
        """Create and potentially send an alert."""
        # Check deduplication
        alert_id = Alert.generate_id(metric_name, anomaly_timestamp)
        
        if self._is_duplicate(alert_id, anomaly_timestamp):
            return None
        
        # Determine severity based on score
        if anomaly_score >= 0.9:
            severity = AlertSeverity.CRITICAL
        elif anomaly_score >= 0.7:
            severity = AlertSeverity.HIGH
        elif anomaly_score >= 0.5:
            severity = AlertSeverity.MEDIUM
        else:
            severity = AlertSeverity.LOW
        
        alert = Alert(
            alert_id=alert_id,
            metric_name=metric_name,
            anomaly_timestamp=anomaly_timestamp,
            severity=severity,
            anomaly_score=anomaly_score,
            root_cause_summary=root_cause_summary,
            recommended_action=recommended_action,
            affected_metrics=affected_metrics or [],
            causal_chain=causal_chain or [],
            counterfactual_impact=counterfactual_impact,
            metadata=metadata or {},
        )
        
        # Add to queue
        self._alert_queue.append(alert)
        self._recent_alerts[alert_id] = datetime.utcnow()
        
        # Try to group into incident
        self._group_into_incident(alert)
        
        # Send if queue is full or alert is critical
        if len(self._alert_queue) >= self.batch_size or severity == AlertSeverity.CRITICAL:
            self.flush_queue()
        
        return alert
    
    def _is_duplicate(self, alert_id: str, timestamp: datetime) -> bool:
        """Check if alert is a duplicate within dedup window."""
        if alert_id not in self._recent_alerts:
            return False
        
        last_seen = self._recent_alerts[alert_id]
        return (timestamp - last_seen) < self.dedup_window
    
    def _group_into_incident(self, alert: Alert) -> None:
        """Group alert into existing or new incident."""
        # Find related incidents by causal chain overlap
        related_incident = None
        
        for incident in self._incidents.values():
            if incident.status == "open":
                # Check for causal chain overlap
                chain_overlap = set(alert.causal_chain) & set(incident.alerts[0].causal_chain)
                if chain_overlap or alert.metric_name == incident.primary_metric:
                    related_incident = incident
                    break
        
        if related_incident:
            related_incident.alerts.append(alert)
            related_incident.updated_at = datetime.utcnow()
        else:
            # Create new incident
            incident_id = Incident.generate_id([alert.metric_name], alert.anomaly_timestamp)
            incident = Incident(
                incident_id=incident_id,
                alerts=[alert],
                primary_metric=alert.metric_name,
                root_cause=alert.root_cause_summary,
                status="open",
            )
            self._incidents[incident_id] = incident
    
    def flush_queue(self) -> dict[str, bool]:
        """Send all queued alerts and incidents."""
        results = {"alerts_sent": 0, "incidents_sent": 0}
        
        # Send individual alerts
        for alert in self._alert_queue:
            for channel in self._channels.values():
                if channel.send(alert):
                    results["alerts_sent"] += 1
        
        # Send new incidents
        for incident in self._incidents.values():
            if incident.status == "open" and len(incident.alerts) > 1:
                for channel in self._channels.values():
                    if channel.send_incident(incident):
                        results["incidents_sent"] += 1
                incident.status = "investigating"
        
        self._alert_queue.clear()
        return results
    
    def get_open_incidents(self) -> list[Incident]:
        """Get all open incidents."""
        return [i for i in self._incidents.values() if i.status in ("open", "investigating")]
    
    def resolve_incident(self, incident_id: str) -> bool:
        """Mark an incident as resolved."""
        if incident_id not in self._incidents:
            return False
        
        incident = self._incidents[incident_id]
        incident.status = "resolved"
        incident.updated_at = datetime.utcnow()
        
        for alert in incident.alerts:
            alert.resolved = True
        
        return True
    
    def cleanup_old_alerts(self, max_age_hours: int = 24) -> None:
        """Remove old alerts from tracking."""
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        
        self._recent_alerts = {
            k: v for k, v in self._recent_alerts.items()
            if v > cutoff
        }
        
        # Cleanup resolved incidents older than max_age_hours
        self._incidents = {
            k: v for k, v in self._incidents.items()
            if v.status != "resolved" or v.updated_at > cutoff
        }
