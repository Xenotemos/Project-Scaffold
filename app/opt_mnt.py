"""optMNT — Operational Monitor for the Living AI organism.

Higher-level monitor that consumes auxMNT reports and boot manifests to produce
operator-facing summaries, trend analysis, and actionable recommendations.
Where auxMNT is the flight-data recorder, optMNT is mission control.

Responsibilities:
  - Aggregate auxMNT findings into domain health bands
  - Track trend direction (improving / stable / degrading) across snapshots
  - Detect anomaly patterns (repeated CRITs, oscillating metrics)
  - Produce a single operator-readable status block
  - Expose a structured dict for the /telemetry/snapshot endpoint
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.aux_mnt import AuxReport, DiagnosticFinding

logger = logging.getLogger("living_ai.opt_mnt")


class HealthBand:
    NOMINAL = "NOMINAL"
    ADVISORY = "ADVISORY"
    CAUTION = "CAUTION"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class DomainStatus:
    domain: str
    band: str = HealthBand.NOMINAL
    score: float = 1.0
    trend: str = "stable"  # "improving", "stable", "degrading"
    finding_count: int = 0
    crit_count: int = 0
    warn_count: int = 0
    top_findings: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OperationalReport:
    timestamp: str = ""
    elapsed_ms: float = 0.0
    overall_band: str = HealthBand.NOMINAL
    overall_score: float = 1.0
    boot_outcome: str = "UNKNOWN"
    session_id: int = 0
    domains: dict[str, DomainStatus] = field(default_factory=dict)
    recommendations: list[str] = field(default_factory=list)
    aux_report_ref: str = ""

    def summary_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "overall_band": self.overall_band,
            "overall_score": round(self.overall_score, 4),
            "boot_outcome": self.boot_outcome,
            "session_id": self.session_id,
            "domains": {
                name: {
                    "band": ds.band,
                    "score": round(ds.score, 4),
                    "trend": ds.trend,
                    "findings": ds.finding_count,
                    "critical": ds.crit_count,
                    "warnings": ds.warn_count,
                    "top_findings": ds.top_findings[:3],
                }
                for name, ds in self.domains.items()
            },
            "recommendations": self.recommendations,
        }


def _score_to_band(score: float) -> str:
    if score >= 0.95:
        return HealthBand.NOMINAL
    if score >= 0.85:
        return HealthBand.ADVISORY
    if score >= 0.70:
        return HealthBand.CAUTION
    if score >= 0.50:
        return HealthBand.WARNING
    return HealthBand.CRITICAL


class OperationalMonitor:
    """Consume auxMNT reports and produce operator-facing status."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self._history: list[AuxReport] = []
        self._max_history = 50

    def ingest(self, aux_report: AuxReport) -> None:
        self._history.append(aux_report)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    def evaluate(
        self,
        aux_report: AuxReport,
        *,
        boot_manifest: Mapping[str, Any] | None = None,
        session_id: int = 0,
    ) -> OperationalReport:
        start = time.monotonic()
        self.ingest(aux_report)

        op = OperationalReport(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            boot_outcome=(boot_manifest or {}).get("outcome", "UNKNOWN"),
            session_id=session_id,
            aux_report_ref=aux_report.timestamp,
        )

        target_domains = ["RENDER", "TELEMETRY", "COMMS", "ENDOCRINE", "AFFECT"]
        for domain in target_domains:
            ds = self._build_domain_status(domain, aux_report)
            op.domains[domain] = ds

        scores = [ds.score for ds in op.domains.values()]
        op.overall_score = sum(scores) / max(1, len(scores))
        op.overall_band = _score_to_band(op.overall_score)

        self._generate_recommendations(op, boot_manifest)
        op.elapsed_ms = (time.monotonic() - start) * 1000.0
        self._persist_report(op)
        return op

    def _build_domain_status(self, domain: str, aux: AuxReport) -> DomainStatus:
        score = aux.scores.get(domain, 1.0)
        domain_findings = [f for f in aux.findings if f.domain == domain]
        crits = sum(1 for f in domain_findings if f.severity == "CRIT")
        warns = sum(1 for f in domain_findings if f.severity == "WARN")

        trend = self._compute_trend(domain)

        top_findings = []
        for f in sorted(domain_findings, key=lambda x: {"CRIT": 0, "WARN": 1, "INFO": 2}.get(x.severity, 3)):
            top_findings.append({
                "code": f.code, "severity": f.severity,
                "message": f.message, "detail": f.detail,
            })
            if len(top_findings) >= 3:
                break

        return DomainStatus(
            domain=domain,
            band=_score_to_band(score),
            score=score,
            trend=trend,
            finding_count=len(domain_findings),
            crit_count=crits,
            warn_count=warns,
            top_findings=top_findings,
        )

    def _compute_trend(self, domain: str) -> str:
        if len(self._history) < 2:
            return "stable"
        recent_scores = [r.scores.get(domain, 1.0) for r in self._history[-5:]]
        if len(recent_scores) < 2:
            return "stable"
        first_half = recent_scores[: len(recent_scores) // 2]
        second_half = recent_scores[len(recent_scores) // 2 :]
        avg_first = sum(first_half) / max(1, len(first_half))
        avg_second = sum(second_half) / max(1, len(second_half))
        delta = avg_second - avg_first
        if delta > 0.05:
            return "improving"
        if delta < -0.05:
            return "degrading"
        return "stable"

    def _generate_recommendations(
        self, op: OperationalReport, manifest: Mapping[str, Any] | None,
    ) -> None:
        if op.boot_outcome == "ABORT":
            op.recommendations.append(
                "Boot aborted — review boot_manifest.json for phase-level hard failures "
                "before restarting."
            )
        elif op.boot_outcome == "DEGRADED":
            op.recommendations.append(
                "Boot completed in degraded mode — some subsystems may not function. "
                "Check auxMNT findings for soft-failure details."
            )

        for name, ds in op.domains.items():
            if ds.band == HealthBand.CRITICAL:
                op.recommendations.append(
                    f"[{name}] CRITICAL — immediate investigation required. "
                    f"{ds.crit_count} critical finding(s)."
                )
            elif ds.band == HealthBand.WARNING:
                op.recommendations.append(
                    f"[{name}] WARNING — performance may be impaired. "
                    f"Review {ds.warn_count} warning(s)."
                )
            if ds.trend == "degrading":
                op.recommendations.append(
                    f"[{name}] Trend is DEGRADING over recent snapshots — "
                    "monitor closely."
                )

        if not op.recommendations:
            op.recommendations.append("All systems nominal. No operator action required.")

    def _persist_report(self, report: OperationalReport) -> None:
        try:
            out_path = self.base_dir / "logs" / "opt_mnt_report.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report.summary_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("optMNT: failed to persist report: %s", exc)

        try:
            jsonl_path = self.base_dir / "logs" / "opt_mnt_history.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(report.summary_dict(), ensure_ascii=False) + "\n")
        except Exception:
            pass


__all__ = [
    "OperationalMonitor",
    "OperationalReport",
    "DomainStatus",
    "HealthBand",
]
