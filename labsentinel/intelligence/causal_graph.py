"""Causal Evidence Graph separating observed facts from inferred root causes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from labsentinel.faults.catalog import FAULT_CATALOG
from labsentinel.intelligence.detectors import RuleHit


@dataclass
class CausalNode:
    id: str
    node_type: str  # OBSERVED_FACT | DETECTOR_SIGNAL | INFERRED_CAUSE | SAMPLE_IMPACT | RECOMMENDED_ACTION
    label: str
    metadata: Dict[str, Any]


@dataclass
class CausalEdge:
    source: str
    target: str
    relation: str
    weight: float


@dataclass
class CausalEvidenceGraph:
    nodes: List[CausalNode]
    edges: List[CausalEdge]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
        }


def build_causal_evidence_graph(
    rule_hits: List[RuleHit],
    if_score: float,
    ae_score: float,
    inferred_fault_code: str,
    sample_impact: str,
    recommended_action: str,
    confidence: float,
) -> CausalEvidenceGraph:
    """Construct a directed causal evidence graph with strict fact vs inference separation."""
    nodes: List[CausalNode] = []
    edges: List[CausalEdge] = []

    # 1. Observed fact nodes from rule hits
    for idx, hit in enumerate(rule_hits):
        fid = f"fact_{idx}_{hit.rule_id}"
        nodes.append(
            CausalNode(
                id=fid,
                node_type="OBSERVED_FACT",
                label=f"{hit.signal}={hit.observed_value} (thr {hit.threshold})",
                metadata={"rule_id": hit.rule_id, "severity_score": hit.severity_score},
            )
        )
        edges.append(CausalEdge(source=fid, target="cause_root", relation="supports", weight=hit.severity_score))

    # 2. Statistical / neural detector signal nodes
    if if_score > 0.35:
        nodes.append(
            CausalNode(
                id="det_if",
                node_type="DETECTOR_SIGNAL",
                label=f"IsolationForest anomaly={if_score:.2f}",
                metadata={"score": if_score},
            )
        )
        edges.append(CausalEdge(source="det_if", target="cause_root", relation="corroborates", weight=if_score))

    if ae_score > 0.35:
        nodes.append(
            CausalNode(
                id="det_ae",
                node_type="DETECTOR_SIGNAL",
                label=f"Autoencoder recon_err={ae_score:.2f}",
                metadata={"score": ae_score},
            )
        )
        edges.append(CausalEdge(source="det_ae", target="cause_root", relation="corroborates", weight=ae_score))

    # 3. Inferred root cause node
    fdef = FAULT_CATALOG.get(inferred_fault_code)
    cause_label = f"{inferred_fault_code}: {fdef.name}" if fdef else inferred_fault_code
    nodes.append(
        CausalNode(
            id="cause_root",
            node_type="INFERRED_CAUSE",
            label=f"{cause_label} (conf={confidence:.2f})",
            metadata={"fault_code": inferred_fault_code, "confidence": confidence},
        )
    )

    # 4. Sample impact & recommended recovery action
    nodes.append(
        CausalNode(
            id="impact_sample",
            node_type="SAMPLE_IMPACT",
            label=f"Sample State -> {sample_impact}",
            metadata={"sample_state": sample_impact},
        )
    )
    edges.append(CausalEdge(source="cause_root", target="impact_sample", relation="causes_impact", weight=1.0))

    nodes.append(
        CausalNode(
            id="action_rec",
            node_type="RECOMMENDED_ACTION",
            label=recommended_action,
            metadata={"action": recommended_action},
        )
    )
    edges.append(CausalEdge(source="cause_root", target="action_rec", relation="mitigated_by", weight=confidence))

    return CausalEvidenceGraph(nodes=nodes, edges=edges)
