"""auxMNT — Auxiliary Monitor for the Living AI organism.

Continuously observes internal subsystem health, telemetry honesty, render
fidelity, and inter-component communication quality.  Produces structured
diagnostic reports consumed by the boot manifest, operator dashboards, and
the optMNT operational layer.

Monitored domains:
  RENDER     – telemetry snapshot completeness, JSON serialisation integrity
  TELEMETRY  – signal honesty (drift vs clamped), log pipeline liveness
  COMMS      – inter-component message latency, missing-field audits
  ENDOCRINE  – hormone range compliance, baseline drift detection
  AFFECT     – trait coherence, tag stability
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger("living_ai.aux_mnt")


@dataclass
class DiagnosticFinding:
    domain: str
    severity: str  # "INFO", "WARN", "CRIT"
    code: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuxReport:
    """A single auxiliary-monitor report snapshot."""

    timestamp: str = ""
    elapsed_ms: float = 0.0
    findings: list[DiagnosticFinding] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "CRIT")

    @property
    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARN")

    def summary_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "total_findings": len(self.findings),
            "critical": self.critical_count,
            "warnings": self.warn_count,
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "findings": [
                {
                    "domain": f.domain,
                    "severity": f.severity,
                    "code": f.code,
                    "message": f.message,
                    "detail": f.detail,
                }
                for f in self.findings
            ],
        }


class AuxiliaryMonitor:
    """Run all diagnostic probes and produce an AuxReport."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent

    def run(
        self,
        *,
        state_engine: Any | None = None,
        runtime_state: Any | None = None,
        telemetry_snapshot: Mapping[str, Any] | None = None,
        boot_manifest: Mapping[str, Any] | None = None,
    ) -> AuxReport:
        report = AuxReport(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        )
        start = time.monotonic()

        self._probe_render(report, telemetry_snapshot)
        self._probe_telemetry_honesty(report, telemetry_snapshot, runtime_state)
        self._probe_comms(report, telemetry_snapshot, runtime_state, state_engine)
        self._probe_endocrine(report, state_engine)
        self._probe_affect(report, state_engine)
        self._probe_log_pipeline(report)
        self._probe_boot_manifest(report, boot_manifest)

        report.elapsed_ms = (time.monotonic() - start) * 1000.0
        self._compute_scores(report)
        self._persist_report(report)
        return report

    # ------------------------------------------------------------------ #
    # RENDER domain                                                        #
    # ------------------------------------------------------------------ #

    def _probe_render(self, report: AuxReport, snapshot: Mapping[str, Any] | None) -> None:
        if snapshot is None:
            report.findings.append(DiagnosticFinding(
                domain="RENDER", severity="WARN", code="RND-001",
                message="No telemetry snapshot available for render audit",
            ))
            return

        required_top_keys = [
            "timestamp", "session_id", "profile", "state", "metrics",
        ]
        for key in required_top_keys:
            if key not in snapshot:
                report.findings.append(DiagnosticFinding(
                    domain="RENDER", severity="WARN", code="RND-002",
                    message=f"Telemetry snapshot missing key: {key}",
                    detail={"key": key},
                ))

        try:
            serialized = json.dumps(snapshot, ensure_ascii=False)
            if len(serialized) > 0:
                pass  # serialization OK
        except (TypeError, ValueError) as exc:
            report.findings.append(DiagnosticFinding(
                domain="RENDER", severity="CRIT", code="RND-003",
                message=f"Telemetry snapshot not JSON-serializable: {exc}",
            ))
            return

        state_block = snapshot.get("state") or {}
        hormones = state_block.get("hormones") or {}
        expected_hormones = {"dopamine", "serotonin", "cortisol", "oxytocin", "noradrenaline"}
        missing_h = expected_hormones - set(hormones.keys())
        if missing_h:
            report.findings.append(DiagnosticFinding(
                domain="RENDER", severity="WARN", code="RND-004",
                message=f"Hormone render incomplete: missing {missing_h}",
                detail={"missing": list(missing_h)},
            ))

        metrics_block = snapshot.get("metrics") or {}
        for metric_name in ("authenticity_score", "assistant_drift", "self_preoccupation"):
            entry = metrics_block.get(metric_name)
            if not isinstance(entry, dict):
                report.findings.append(DiagnosticFinding(
                    domain="RENDER", severity="WARN", code="RND-005",
                    message=f"Metric '{metric_name}' not rendered or invalid type",
                    detail={"metric": metric_name, "type": type(entry).__name__},
                ))

    # ------------------------------------------------------------------ #
    # TELEMETRY HONESTY domain                                             #
    # ------------------------------------------------------------------ #

    def _probe_telemetry_honesty(
        self,
        report: AuxReport,
        snapshot: Mapping[str, Any] | None,
        runtime_state: Any | None,
    ) -> None:
        if snapshot is None:
            return

        metrics = snapshot.get("metrics") or {}
        for name in ("authenticity_score", "assistant_drift", "self_preoccupation"):
            entry = metrics.get(name)
            if not isinstance(entry, dict):
                continue
            value = entry.get("value")
            threshold = entry.get("threshold")
            mode = entry.get("mode")
            meets = entry.get("meets_target")
            if value is not None and threshold is not None and mode and meets is not None:
                actual_meets = value >= threshold if mode == "min" else value <= threshold
                if actual_meets != meets:
                    report.findings.append(DiagnosticFinding(
                        domain="TELEMETRY", severity="CRIT", code="TEL-001",
                        message=f"Metric '{name}' meets_target flag disagrees with recalculated value",
                        detail={
                            "name": name, "value": value, "threshold": threshold,
                            "mode": mode, "reported": meets, "actual": actual_meets,
                        },
                    ))

        last_delta = snapshot.get("last_hormone_delta") or {}
        if last_delta:
            for hormone, delta in last_delta.items():
                if isinstance(delta, (int, float)) and abs(delta) > 15.0:
                    report.findings.append(DiagnosticFinding(
                        domain="TELEMETRY", severity="WARN", code="TEL-002",
                        message=f"Large baseline delta reported for {hormone}: {delta}",
                        detail={"hormone": hormone, "delta": delta},
                    ))

        affect_head = snapshot.get("affect_head") or {}
        if affect_head:
            scores = affect_head.get("scores") or {}
            for dim in ("valence", "intimacy", "tension"):
                val = scores.get(dim)
                if isinstance(val, (int, float)) and abs(val) > 1.5:
                    report.findings.append(DiagnosticFinding(
                        domain="TELEMETRY", severity="WARN", code="TEL-003",
                        message=f"Affect head '{dim}' outside [-1.5, 1.5]: {val}",
                        detail={"dimension": dim, "value": val},
                    ))

    # ------------------------------------------------------------------ #
    # COMMS domain                                                         #
    # ------------------------------------------------------------------ #

    def _probe_comms(
        self,
        report: AuxReport,
        snapshot: Mapping[str, Any] | None,
        runtime_state: Any | None,
        state_engine: Any | None,
    ) -> None:
        if snapshot is None and runtime_state is None and state_engine is None:
            report.findings.append(DiagnosticFinding(
                domain="COMMS", severity="WARN", code="COM-001",
                message="No subsystem references available for comm audit",
            ))
            return

        if state_engine is not None:
            if not hasattr(state_engine, "hormone_system") or state_engine.hormone_system is None:
                report.findings.append(DiagnosticFinding(
                    domain="COMMS", severity="CRIT", code="COM-002",
                    message="StateEngine lacks hormone_system binding",
                ))
            if not hasattr(state_engine, "memory_manager") or state_engine.memory_manager is None:
                report.findings.append(DiagnosticFinding(
                    domain="COMMS", severity="CRIT", code="COM-003",
                    message="StateEngine lacks memory_manager binding",
                ))
            try:
                mood = state_engine.state.get("mood")
                if not mood:
                    report.findings.append(DiagnosticFinding(
                        domain="COMMS", severity="WARN", code="COM-004",
                        message="StateEngine mood is empty/None",
                    ))
            except Exception as exc:
                report.findings.append(DiagnosticFinding(
                    domain="COMMS", severity="WARN", code="COM-005",
                    message=f"StateEngine state read failed: {exc}",
                ))

        if runtime_state is not None:
            expected_attrs = [
                "session_counter", "auth_history", "drift_history",
                "self_history", "last_controller_result", "reinforcement_tracker",
            ]
            for attr in expected_attrs:
                if not hasattr(runtime_state, attr):
                    report.findings.append(DiagnosticFinding(
                        domain="COMMS", severity="WARN", code="COM-006",
                        message=f"RuntimeState missing attribute: {attr}",
                        detail={"attribute": attr},
                    ))

        if snapshot is not None:
            controller = snapshot.get("controller")
            controller_input = snapshot.get("controller_input")
            if controller is None and controller_input is None:
                report.findings.append(DiagnosticFinding(
                    domain="COMMS", severity="INFO", code="COM-007",
                    message="No controller data in telemetry (may be pre-first-turn)",
                ))

    # ------------------------------------------------------------------ #
    # ENDOCRINE domain                                                     #
    # ------------------------------------------------------------------ #

    def _probe_endocrine(self, report: AuxReport, state_engine: Any | None) -> None:
        if state_engine is None:
            return
        try:
            hormones = state_engine.hormone_system.get_state()
            baseline = state_engine.hormone_system.baseline()
        except Exception as exc:
            report.findings.append(DiagnosticFinding(
                domain="ENDOCRINE", severity="CRIT", code="END-001",
                message=f"Failed to read endocrine state: {exc}",
            ))
            return

        for name, val in hormones.items():
            if not (0.0 <= val <= 100.0):
                report.findings.append(DiagnosticFinding(
                    domain="ENDOCRINE", severity="CRIT", code="END-002",
                    message=f"Hormone '{name}' out of [0, 100]: {val}",
                    detail={"hormone": name, "value": val},
                ))
            base = baseline.get(name, 50.0)
            drift = abs(val - base)
            if drift > 35.0:
                report.findings.append(DiagnosticFinding(
                    domain="ENDOCRINE", severity="WARN", code="END-003",
                    message=f"Hormone '{name}' drifted {drift:.1f} from baseline",
                    detail={"hormone": name, "current": val, "baseline": base, "drift": drift},
                ))

        for name, base_val in baseline.items():
            if not (0.0 <= base_val <= 100.0):
                report.findings.append(DiagnosticFinding(
                    domain="ENDOCRINE", severity="WARN", code="END-004",
                    message=f"Baseline '{name}' out of [0, 100]: {base_val}",
                    detail={"hormone": name, "baseline": base_val},
                ))

    # ------------------------------------------------------------------ #
    # AFFECT domain                                                        #
    # ------------------------------------------------------------------ #

    def _probe_affect(self, report: AuxReport, state_engine: Any | None) -> None:
        if state_engine is None:
            return
        try:
            traits = state_engine.trait_snapshot()
            tags = state_engine.trait_tags()
        except Exception as exc:
            report.findings.append(DiagnosticFinding(
                domain="AFFECT", severity="WARN", code="AFF-001",
                message=f"Trait snapshot read failed: {exc}",
            ))
            return
        if traits is None:
            report.findings.append(DiagnosticFinding(
                domain="AFFECT", severity="INFO", code="AFF-002",
                message="Trait snapshot is None (pre-initialization)",
            ))
            return
        for field_name in ("steadiness", "curiosity", "warmth", "tension"):
            val = getattr(traits, field_name, None)
            if val is not None and not (-1.0 <= val <= 1.0):
                report.findings.append(DiagnosticFinding(
                    domain="AFFECT", severity="WARN", code="AFF-003",
                    message=f"Trait '{field_name}' outside [-1, 1]: {val}",
                    detail={"trait": field_name, "value": val},
                ))

    # ------------------------------------------------------------------ #
    # LOG PIPELINE                                                         #
    # ------------------------------------------------------------------ #

    def _probe_log_pipeline(self, report: AuxReport) -> None:
        log_files = {
            "sampling_snapshots": self.base_dir / "logs" / "sampling_snapshots.jsonl",
            "reinforcement_metrics": self.base_dir / "logs" / "reinforcement_metrics.jsonl",
            "endocrine_turns": self.base_dir / "logs" / "endocrine_turns.jsonl",
            "hormone_trace": self.base_dir / "logs" / "hormone_trace.jsonl",
            "affect_head_telemetry": self.base_dir / "logs" / "affect_head_telemetry.jsonl",
            "boot_manifest": self.base_dir / "logs" / "boot_manifest.json",
        }
        for name, path in log_files.items():
            if not path.exists():
                report.findings.append(DiagnosticFinding(
                    domain="TELEMETRY", severity="INFO", code="LOG-001",
                    message=f"Log file not yet created: {name}",
                    detail={"path": str(path)},
                ))
            elif path.stat().st_size == 0:
                report.findings.append(DiagnosticFinding(
                    domain="TELEMETRY", severity="INFO", code="LOG-002",
                    message=f"Log file empty: {name}",
                    detail={"path": str(path)},
                ))

    # ------------------------------------------------------------------ #
    # BOOT MANIFEST cross-check                                            #
    # ------------------------------------------------------------------ #

    def _probe_boot_manifest(self, report: AuxReport, manifest: Mapping[str, Any] | None) -> None:
        if manifest is None:
            report.findings.append(DiagnosticFinding(
                domain="COMMS", severity="INFO", code="MNF-001",
                message="No boot manifest provided for cross-check",
            ))
            return
        outcome = manifest.get("outcome", "UNKNOWN")
        if outcome == "ABORT":
            report.findings.append(DiagnosticFinding(
                domain="COMMS", severity="CRIT", code="MNF-002",
                message="Boot manifest reports ABORT outcome",
                detail={"outcome": outcome},
            ))
        elif outcome == "DEGRADED":
            report.findings.append(DiagnosticFinding(
                domain="COMMS", severity="WARN", code="MNF-003",
                message="Boot manifest reports DEGRADED mode",
                detail={"outcome": outcome},
            ))
        phases = manifest.get("phases") or []
        for phase in phases:
            if isinstance(phase, dict) and phase.get("status") == "NO-GO-HARD":
                report.findings.append(DiagnosticFinding(
                    domain="COMMS", severity="CRIT", code="MNF-004",
                    message=f"Phase '{phase.get('name')}' had hard failure during boot",
                    detail=phase,
                ))

    # ------------------------------------------------------------------ #
    # Scoring                                                              #
    # ------------------------------------------------------------------ #

    def _compute_scores(self, report: AuxReport) -> None:
        domains = {"RENDER", "TELEMETRY", "COMMS", "ENDOCRINE", "AFFECT"}
        for domain in domains:
            domain_findings = [f for f in report.findings if f.domain == domain]
            crits = sum(1 for f in domain_findings if f.severity == "CRIT")
            warns = sum(1 for f in domain_findings if f.severity == "WARN")
            penalty = crits * 0.25 + warns * 0.08
            report.scores[domain] = round(max(0.0, 1.0 - penalty), 4)

        all_scores = list(report.scores.values())
        report.scores["OVERALL"] = round(sum(all_scores) / max(1, len(all_scores)), 4)

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def _persist_report(self, report: AuxReport) -> None:
        try:
            out_path = self.base_dir / "logs" / "aux_mnt_report.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report.summary_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("auxMNT: failed to persist report: %s", exc)

        try:
            jsonl_path = self.base_dir / "logs" / "aux_mnt_history.jsonl"
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(report.summary_dict(), ensure_ascii=False) + "\n")
        except Exception:
            pass


__all__ = ["AuxiliaryMonitor", "AuxReport", "DiagnosticFinding"]
