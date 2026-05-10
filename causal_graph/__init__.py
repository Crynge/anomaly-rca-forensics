"""
Causal Graph Module for Root Cause Analysis.

Implements:
- CausalDAG: Directed Acyclic Graph for business metrics
- RCASngine: Root cause analysis using causal back-traversal
- ECAS: Expected Conditional Anomaly Score calculator
- GESWrapper: Greedy Equivalence Search for structure learning
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any, Optional, Protocol
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum
import warnings

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore

try:
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.search.ScoreBased.GES import ges
except ImportError:
    pc = None  # type: ignore
    ges = None  # type: ignore


class EdgeType(Enum):
    """Types of causal edges."""
    DIRECT = "direct"
    INDIRECT = "indirect"
    CONFOUNDED = "confounded"
    TEMPORAL = "temporal"


@dataclass
class CausalEdge:
    """Represents a causal relationship between two nodes."""
    
    source: str
    target: str
    edge_type: EdgeType
    strength: float  # 0 to 1
    confidence: float  # Statistical confidence
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type.value,
            "strength": self.strength,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


@dataclass
class RootCauseResult:
    """Result of root cause analysis."""
    
    target_metric: str
    anomaly_timestamp: pd.Timestamp
    root_causes: list[RootCauseNode]
    causal_chain: list[str]
    total_impact: float
    explanation: str
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "target_metric": self.target_metric,
            "anomaly_timestamp": self.anomaly_timestamp.isoformat(),
            "root_causes": [rc.to_dict() for rc in self.root_causes],
            "causal_chain": self.causal_chain,
            "total_impact": self.total_impact,
            "explanation": self.explanation,
        }


@dataclass
class RootCauseNode:
    """A node identified as a root cause."""
    
    node_id: str
    metric_name: str
    confidence: float
    impact_score: float
    anomaly_magnitude: float
    ecas_score: float
    depth: int
    path_from_target: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "node_id": self.node_id,
            "metric_name": self.metric_name,
            "confidence": self.confidence,
            "impact_score": self.impact_score,
            "anomaly_magnitude": self.anomaly_magnitude,
            "ecas_score": self.ecas_score,
            "depth": self.depth,
            "path_from_target": self.path_from_target,
            "metadata": self.metadata,
        }


class CausalDAG:
    """
    Directed Acyclic Graph for business metrics causality.
    
    Supports both expert-defined and learned structures.
    Provides methods for traversal and causal inference.
    """
    
    DEFAULT_BUSINESS_DAG = {
        # Marketing funnel
        ("ad_spend", "impressions"): {"type": EdgeType.DIRECT, "strength": 0.9},
        ("impressions", "clicks"): {"type": EdgeType.DIRECT, "strength": 0.8},
        ("clicks", "ctr"): {"type": EdgeType.DIRECT, "strength": 0.7},
        ("clicks", "sessions"): {"type": EdgeType.DIRECT, "strength": 0.85},
        
        # Conversion funnel
        ("sessions", "conversion_rate"): {"type": EdgeType.DIRECT, "strength": 0.6},
        ("conversion_rate", "revenue"): {"type": EdgeType.DIRECT, "strength": 0.95},
        ("sessions", "revenue"): {"type": EdgeType.INDIRECT, "strength": 0.7},
        
        # Quality metrics
        ("site_speed", "conversion_rate"): {"type": EdgeType.DIRECT, "strength": 0.5},
        ("api_error_rate", "conversion_rate"): {"type": EdgeType.DIRECT, "strength": 0.6},
        ("support_tickets", "churn_rate"): {"type": EdgeType.DIRECT, "strength": 0.4},
        
        # Revenue impacts
        ("refunds", "net_revenue"): {"type": EdgeType.DIRECT, "strength": 0.8},
        ("revenue", "net_revenue"): {"type": EdgeType.DIRECT, "strength": 0.9},
        ("churn_rate", "ltv"): {"type": EdgeType.DIRECT, "strength": 0.7},
        ("net_revenue", "ltv"): {"type": EdgeType.DIRECT, "strength": 0.8},
        
        # External factors
        ("competitor_activity", "conversion_rate"): {"type": EdgeType.CONFOUNDED, "strength": 0.3},
        ("seasonality", "revenue"): {"type": EdgeType.TEMPORAL, "strength": 0.6},
        ("deployment_events", "api_error_rate"): {"type": EdgeType.DIRECT, "strength": 0.8},
    }
    
    def __init__(self, store: str = "memory"):
        self.store = store
        self._graph: Optional[nx.DiGraph] = None
        self._edges: dict[tuple[str, str], dict[str, Any]] = {}
        self._node_data: dict[str, dict[str, Any]] = {}
        
        if store == "memory":
            self._init_memory_graph()
        elif store == "neo4j":
            self._init_neo4j_graph()
        else:
            raise ValueError(f"Unknown store type: {store}")
    
    def _init_memory_graph(self) -> None:
        """Initialize in-memory NetworkX graph."""
        if nx is None:
            raise ImportError("networkx is required for in-memory graph storage")
        
        self._graph = nx.DiGraph()
        
        # Add default edges
        for (source, target), attrs in self.DEFAULT_BUSINESS_DAG.items():
            self.add_edge(source, target, **attrs)
    
    def _init_neo4j_graph(self) -> None:
        """Initialize Neo4j connection (placeholder)."""
        warnings.warn("Neo4j storage not fully implemented, falling back to memory")
        self._init_memory_graph()
    
    def add_edge(
        self,
        source: str,
        target: str,
        edge_type: EdgeType = EdgeType.DIRECT,
        strength: float = 0.5,
        confidence: float = 0.8,
        **metadata: Any,
    ) -> None:
        """Add a causal edge to the graph."""
        if self._graph is None:
            raise RuntimeError("Graph not initialized")
        
        self._graph.add_edge(source, target, **{
            "edge_type": edge_type.value,
            "strength": strength,
            "confidence": confidence,
            **metadata,
        })
        
        self._edges[(source, target)] = {
            "edge_type": edge_type,
            "strength": strength,
            "confidence": confidence,
            "metadata": metadata,
        }
    
    def add_node(self, node_id: str, **attributes: Any) -> None:
        """Add a node to the graph."""
        if self._graph is None:
            raise RuntimeError("Graph not initialized")
        
        self._graph.add_node(node_id, **attributes)
        self._node_data[node_id] = attributes
    
    def get_parents(self, node_id: str) -> list[str]:
        """Get direct parents of a node."""
        if self._graph is None:
            return []
        return list(self._graph.predecessors(node_id))
    
    def get_children(self, node_id: str) -> list[str]:
        """Get direct children of a node."""
        if self._graph is None:
            return []
        return list(self._graph.successors(node_id))
    
    def get_ancestors(self, node_id: str, max_depth: int = -1) -> set[str]:
        """Get all ancestors up to max_depth."""
        if self._graph is None:
            return set()
        
        if max_depth < 0:
            return nx.ancestors(self._graph, node_id)
        
        ancestors = set()
        queue = [(n, 0) for n in self.get_parents(node_id)]
        
        while queue:
            node, depth = queue.pop(0)
            if node not in ancestors and depth <= max_depth:
                ancestors.add(node)
                if depth < max_depth:
                    for parent in self.get_parents(node):
                        queue.append((parent, depth + 1))
        
        return ancestors
    
    def get_path(self, source: str, target: str) -> Optional[list[str]]:
        """Get shortest causal path from source to target."""
        if self._graph is None:
            return None
        
        try:
            return nx.shortest_path(self._graph, source, target)
        except nx.NetworkXNoPath:
            return None
    
    def has_edge(self, source: str, target: str) -> bool:
        """Check if edge exists."""
        if self._graph is None:
            return False
        return self._graph.has_edge(source, target)
    
    def get_edge_strength(self, source: str, target: str) -> float:
        """Get strength of an edge."""
        if self._graph is None or not self._graph.has_edge(source, target):
            return 0.0
        return self._graph.edges[source, target].get("strength", 0.5)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert graph to dictionary representation."""
        if self._graph is None:
            return {"nodes": [], "edges": []}
        
        nodes = [{"id": n, **self._graph.nodes[n]} for n in self._graph.nodes()]
        edges = [
            {"source": u, "target": v, **self._graph.edges[u, v]}
            for u, v in self._graph.edges()
        ]
        
        return {"nodes": nodes, "edges": edges}
    
    @property
    def nodes(self) -> list[str]:
        """Get all node IDs."""
        if self._graph is None:
            return []
        return list(self._graph.nodes())
    
    @property
    def num_nodes(self) -> int:
        """Get number of nodes."""
        if self._graph is None:
            return 0
        return self._graph.number_of_nodes()
    
    @property
    def num_edges(self) -> int:
        """Get number of edges."""
        if self._graph is None:
            return 0
        return self._graph.number_of_edges()


class ECASCalculator:
    """
    Expected Conditional Anomaly Score Calculator.
    
    Computes how much of a target node's anomaly can be explained
    by anomalies in its parent nodes.
    """
    
    def __init__(self, dag: CausalDAG):
        self.dag = dag
    
    def compute_ecas(
        self,
        target_node: str,
        parent_anomalies: dict[str, float],
        target_anomaly_score: float,
    ) -> dict[str, float]:
        """
        Compute ECAS for each parent node.
        
        Args:
            target_node: The anomalous target metric
            parent_anomalies: Dict of parent node -> anomaly score
            target_anomaly_score: Anomaly score of target
        
        Returns:
            Dict of parent node -> ECAS score
        """
        parents = self.dag.get_parents(target_node)
        ecas_scores = {}
        
        for parent in parents:
            parent_score = parent_anomalies.get(parent, 0.0)
            edge_strength = self.dag.get_edge_strength(parent, target_node)
            
            # ECAS = parent_anomaly * edge_strength * propagation_factor
            propagation_factor = self._compute_propagation(parent, target_node)
            
            ecas = parent_score * edge_strength * propagation_factor
            ecas_scores[parent] = min(1.0, ecas)
        
        # Normalize if target score is provided
        if target_anomaly_score > 0:
            total_ecas = sum(ecas_scores.values())
            if total_ecas > 0:
                scale = min(1.0, target_anomaly_score / total_ecas)
                ecas_scores = {k: v * scale for k, v in ecas_scores.items()}
        
        return ecas_scores
    
    def _compute_propagation(self, source: str, target: str) -> float:
        """Compute propagation factor along causal path."""
        path = self.dag.get_path(source, target)
        if path is None or len(path) < 2:
            return 1.0
        
        # Multiply edge strengths along path with decay
        propagation = 1.0
        decay = 0.9  # Decay factor per hop
        
        for i in range(len(path) - 1):
            strength = self.dag.get_edge_strength(path[i], path[i + 1])
            propagation *= strength * (decay ** i)
        
        return propagation


class RCASngine:
    """
    Root Cause Analysis Engine.
    
    Performs causal back-traversal from anomalous target metric
    to identify root causes with confidence scores.
    """
    
    def __init__(
        self,
        dag: CausalDAG,
        max_depth: int = 5,
        ecas_threshold: float = 0.7,
    ):
        self.dag = dag
        self.max_depth = max_depth
        self.ecas_threshold = ecas_threshold
        self.ecas_calculator = ECASCalculator(dag)
    
    def analyze(
        self,
        target_metric: str,
        anomaly_timestamp: pd.Timestamp,
        metric_anomaly_scores: dict[str, float],
        metric_values: dict[str, Any],
    ) -> RootCauseResult:
        """
        Perform root cause analysis.
        
        Args:
            target_metric: The anomalous metric to analyze
            anomaly_timestamp: When the anomaly occurred
            metric_anomaly_scores: Dict of metric -> anomaly score
            metric_values: Dict of metric -> current/historical values
        
        Returns:
            RootCauseResult with identified root causes
        """
        root_causes: list[RootCauseNode] = []
        causal_chain: list[str] = [target_metric]
        
        # Start back-traversal from target
        queue = [(target_metric, 0, [target_metric])]
        visited = {target_metric}
        
        target_score = metric_anomaly_scores.get(target_metric, 1.0)
        
        while queue:
            current_node, depth, path = queue.pop(0)
            
            if depth > self.max_depth:
                continue
            
            # Get parents
            parents = self.dag.get_parents(current_node)
            
            if not parents:
                # This is a root cause candidate
                if depth > 0:
                    parent_scores = {p: metric_anomaly_scores.get(p, 0.0) for p in path[:-1]}
                    ecas_scores = self.ecas_calculator.compute_ecas(
                        path[-2] if len(path) > 1 else current_node,
                        parent_scores,
                        metric_anomaly_scores.get(path[-2] if len(path) > 1 else current_node, 0.0),
                    )
                    
                    rc_node = self._create_root_cause_node(
                        node_id=current_node,
                        metric_name=current_node,
                        path=path,
                        anomaly_scores=metric_anomaly_scores,
                        metric_values=metric_values,
                        depth=depth,
                    )
                    
                    if rc_node.ecas_score >= self.ecas_threshold or rc_node.anomaly_magnitude > 0.3:
                        root_causes.append(rc_node)
                continue
            
            # Process parents
            parent_anomalies = {p: metric_anomaly_scores.get(p, 0.0) for p in parents}
            ecas_scores = self.ecas_calculator.compute_ecas(
                current_node, parent_anomalies, metric_anomaly_scores.get(current_node, 0.0)
            )
            
            for parent in parents:
                if parent in visited:
                    continue
                
                ecas = ecas_scores.get(parent, 0.0)
                
                if ecas >= self.ecas_threshold * 0.5:  # Lower threshold for intermediate nodes
                    visited.add(parent)
                    new_path = path + [parent]
                    causal_chain.append(parent)
                    queue.append((parent, depth + 1, new_path))
        
        # Sort root causes by impact
        root_causes.sort(key=lambda x: x.impact_score, reverse=True)
        
        # Generate explanation
        explanation = self._generate_explanation(target_metric, root_causes, anomaly_timestamp)
        
        # Calculate total impact
        total_impact = sum(rc.impact_score for rc in root_causes)
        
        return RootCauseResult(
            target_metric=target_metric,
            anomaly_timestamp=anomaly_timestamp,
            root_causes=root_causes[:10],  # Top 10 root causes
            causal_chain=list(dict.fromkeys(causal_chain)),  # Preserve order, remove duplicates
            total_impact=min(1.0, total_impact),
            explanation=explanation,
        )
    
    def _create_root_cause_node(
        self,
        node_id: str,
        metric_name: str,
        path: list[str],
        anomaly_scores: dict[str, float],
        metric_values: dict[str, Any],
        depth: int,
    ) -> RootCauseNode:
        """Create a RootCauseNode from analysis results."""
        anomaly_score = anomaly_scores.get(metric_name, 0.0)
        
        # Get anomaly magnitude from values
        values = metric_values.get(metric_name, {})
        current = values.get("current", 0.0)
        expected = values.get("expected", current)
        
        if expected != 0:
            magnitude = abs(current - expected) / abs(expected)
        else:
            magnitude = abs(current - expected) if current != 0 else 0.0
        
        # ECAS score based on position in chain and anomaly score
        path_factor = 1.0 / (len(path) + 1)
        ecas_score = anomaly_score * path_factor * (0.9 ** depth)
        
        # Impact score combines multiple factors
        impact_score = anomaly_score * magnitude * (1.0 / (depth + 1))
        
        # Confidence based on data availability and graph certainty
        confidence = 0.5 + 0.5 * (1.0 / (depth + 1))
        if metric_name in anomaly_scores:
            confidence += 0.2
        
        return RootCauseNode(
            node_id=node_id,
            metric_name=metric_name,
            confidence=min(1.0, confidence),
            impact_score=min(1.0, impact_score),
            anomaly_magnitude=min(1.0, magnitude),
            ecas_score=min(1.0, ecas_score),
            depth=depth,
            path_from_target=path,
            metadata={
                "current_value": current,
                "expected_value": expected,
                "anomaly_score": anomaly_score,
            },
        )
    
    def _generate_explanation(
        self,
        target_metric: str,
        root_causes: list[RootCauseNode],
        timestamp: pd.Timestamp,
    ) -> str:
        """Generate human-readable explanation."""
        if not root_causes:
            return f"No root causes identified for {target_metric} at {timestamp}."
        
        top_cause = root_causes[0]
        explanation_parts = [
            f"Anomaly detected in {target_metric} at {timestamp}.",
            f"Primary root cause: {top_cause.metric_name} ",
            f"(confidence: {top_cause.confidence:.0%}, ",
            f"impact: {top_cause.impact_score:.2f}).",
        ]
        
        if len(root_causes) > 1:
            secondary = root_causes[1:min(4, len(root_causes))]
            secondary_names = [c.metric_name for c in secondary]
            explanation_parts.append(
                f" Contributing factors: {', '.join(secondary_names)}."
            )
        
        return "".join(explanation_parts)


class GESWrapper:
    """
    Wrapper for Greedy Equivalence Search structure learning.
    
    Learns causal structure from observational data.
    """
    
    def __init__(self, max_iterations: int = 100):
        self.max_iterations = max_iterations
        self._learned_graph: Optional[CausalDAG] = None
    
    def learn_structure(self, data: pd.DataFrame) -> CausalDAG:
        """
        Learn causal structure from data using GES.
        
        Args:
            data: DataFrame with metrics as columns
        
        Returns:
            CausalDAG with learned structure
        """
        if ges is None:
            warnings.warn("causallearn not available, using correlation-based fallback")
            return self._correlation_fallback(data)
        
        # Prepare data
        numeric_data = data.select_dtypes(include=[np.number]).dropna()
        
        if numeric_data.shape[0] < 10 or numeric_data.shape[1] < 2:
            warnings.warn("Insufficient data for structure learning")
            return CausalDAG()
        
        # Run GES
        try:
            result = ges(numeric_data.values)
            
            # Convert to CausalDAG
            dag = CausalDAG()
            
            # Add nodes
            for col in numeric_data.columns:
                dag.add_node(col)
            
            # Add edges from adjacency matrix
            if hasattr(result, 'G') and result.G is not None:
                adj_matrix = result.G
                n_nodes = len(numeric_data.columns)
                
                for i in range(n_nodes):
                    for j in range(n_nodes):
                        if i != j and adj_matrix[i, j] != 0:
                            strength = abs(adj_matrix[i, j])
                            dag.add_edge(
                                numeric_data.columns[i],
                                numeric_data.columns[j],
                                strength=min(1.0, strength),
                                confidence=0.7,
                                learned=True,
                            )
            
            self._learned_graph = dag
            return dag
            
        except Exception as e:
            warnings.warn(f"GES failed: {e}, using fallback")
            return self._correlation_fallback(data)
    
    def _correlation_fallback(self, data: pd.DataFrame) -> CausalDAG:
        """Fallback: create DAG based on correlations."""
        dag = CausalDAG()
        
        numeric_data = data.select_dtypes(include=[np.number]).dropna()
        
        if numeric_data.shape[0] < 3:
            return dag
        
        # Add nodes
        for col in numeric_data.columns:
            dag.add_node(col)
        
        # Compute correlation matrix
        corr_matrix = numeric_data.corr()
        
        # Add edges for significant correlations
        threshold = 0.3
        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:
                    corr = corr_matrix.iloc[i, j]
                    if abs(corr) > threshold:
                        # Direction based on column order (heuristic)
                        dag.add_edge(
                            col1, col2,
                            strength=abs(corr),
                            confidence=0.5,
                            method="correlation",
                        )
        
        return dag
