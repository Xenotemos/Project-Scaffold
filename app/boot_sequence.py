"""Aerospace-grade sequential boot protocol for the Living AI organism.

Each phase runs in strict order with pre-checks, initialization, post-verification,
and a GO/NO-GO gate before the next phase is permitted.  Any HARD failure aborts
the sequence; SOFT failures are logged but allow degraded-mode continuation.

Boot phases:
  0  PRE-FLIGHT       filesystem, config, dependency sanity
  1  ENDOCRINE CORE   HormoneSystem init + baseline lock
  2  MEMORY STORES    MemoryManager init + store verification
  3  STATE ENGINE     StateEngine bind (hormones + memory)
  4  AFFECT LAYER     AffectState integration, trait seed
  5  NEURAL CORE      controller policy, hormone model, affect classifier, voice guard
  6  TELEMETRY BUS    log paths, telemetry writers, snapshot pipeline
  7  RUNTIME WIRING   RuntimeSettings, RuntimeState, sampling pipeline
  8  OPERATIONAL       final readiness declaration
"""

from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("living_ai.boot")


class PhaseStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    GO = "GO"
    NO_GO_SOFT = "NO-GO-SOFT"
    NO_GO_HARD = "NO-GO-HARD"
    SKIPPED = "SKIPPED"


@dataclass
class PhaseResult:
    phase_id: int
    name: str
    status: PhaseStatus
    elapsed_ms: float = 0.0
    checks_passed: int = 0
    checks_failed: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status in (PhaseStatus.GO, PhaseStatus.NO_GO_SOFT)


@dataclass
class BootManifest:
    """Full record of the boot sequence for telemetry and post-mortem."""

    started_at: str = ""
    completed_at: str = ""
    total_elapsed_ms: float = 0.0
    outcome: str = "INCOMPLETE"
    phases: list[PhaseResult] = field(default_factory=list)
    hardware_degraded: bool = False

    def summary_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "total_elapsed_ms": round(self.total_elapsed_ms, 2),
            "outcome": self.outcome,
            "hardware_degraded": self.hardware_degraded,
            "phases": [
                {
                    "id": p.phase_id,
                    "name": p.name,
                    "status": p.status.value,
                    "elapsed_ms": round(p.elapsed_ms, 2),
                    "passed": p.checks_passed,
                    "failed": p.checks_failed,
                    "warnings": p.warnings,
                    "errors": p.errors,
                }
                for p in self.phases
            ],
        }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _elapsed_ms(start: float) -> float:
    return (time.monotonic() - start) * 1000.0


class BootSequence:
    """Execute the boot protocol phase-by-phase, collecting a manifest."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.manifest = BootManifest()
        self._phase_registry: list[tuple[int, str, Callable[..., PhaseResult]]] = []
        self._register_phases()

    def _register_phases(self) -> None:
        self._phase_registry = [
            (0, "PRE-FLIGHT", self._phase_preflight),
            (1, "ENDOCRINE CORE", self._phase_endocrine),
            (2, "MEMORY STORES", self._phase_memory),
            (3, "STATE ENGINE", self._phase_state_engine),
            (4, "AFFECT LAYER", self._phase_affect),
            (5, "NEURAL CORE", self._phase_neural),
            (6, "TELEMETRY BUS", self._phase_telemetry),
            (7, "RUNTIME WIRING", self._phase_runtime),
            (8, "OPERATIONAL", self._phase_operational),
        ]

    def execute(self) -> BootManifest:
        """Run every phase in strict order.  Returns the manifest."""
        self.manifest.started_at = _now_iso()
        boot_start = time.monotonic()
        logger.info("=" * 72)
        logger.info("BOOT SEQUENCE INITIATED  %s", self.manifest.started_at)
        logger.info("=" * 72)

        abort = False
        for phase_id, name, handler in self._phase_registry:
            if abort:
                skipped = PhaseResult(phase_id=phase_id, name=name, status=PhaseStatus.SKIPPED)
                self.manifest.phases.append(skipped)
                logger.warning("PHASE %d [%s] SKIPPED (prior hard failure)", phase_id, name)
                continue

            logger.info("-" * 60)
            logger.info("PHASE %d [%s] ... RUNNING", phase_id, name)
            phase_start = time.monotonic()
            try:
                result = handler()
            except Exception as exc:
                result = PhaseResult(
                    phase_id=phase_id,
                    name=name,
                    status=PhaseStatus.NO_GO_HARD,
                    elapsed_ms=_elapsed_ms(phase_start),
                    errors=[f"Unhandled exception: {exc}\n{traceback.format_exc()}"],
                )
            result.elapsed_ms = _elapsed_ms(phase_start)
            self.manifest.phases.append(result)

            status_label = result.status.value
            logger.info(
                "PHASE %d [%s] => %s  (%.1f ms, %d/%d checks)",
                phase_id, name, status_label,
                result.elapsed_ms, result.checks_passed,
                result.checks_passed + result.checks_failed,
            )
            for w in result.warnings:
                logger.warning("  WARN: %s", w)
            for e in result.errors:
                logger.error("  ERR:  %s", e)

            if result.status == PhaseStatus.NO_GO_HARD:
                abort = True
            if result.status == PhaseStatus.NO_GO_SOFT:
                self.manifest.hardware_degraded = True

        self.manifest.total_elapsed_ms = _elapsed_ms(boot_start)
        self.manifest.completed_at = _now_iso()
        if abort:
            self.manifest.outcome = "ABORT"
        elif self.manifest.hardware_degraded:
            self.manifest.outcome = "DEGRADED"
        else:
            self.manifest.outcome = "NOMINAL"

        logger.info("=" * 72)
        logger.info(
            "BOOT SEQUENCE %s  total=%.1f ms",
            self.manifest.outcome, self.manifest.total_elapsed_ms,
        )
        logger.info("=" * 72)
        self._persist_manifest()
        return self.manifest

    # ------------------------------------------------------------------ #
    # Phase implementations                                                #
    # ------------------------------------------------------------------ #

    def _phase_preflight(self) -> PhaseResult:
        r = PhaseResult(phase_id=0, name="PRE-FLIGHT", status=PhaseStatus.GO)
        checks = [
            ("main.py exists", (self.base_dir / "main.py").exists()),
            ("app/ package", (self.base_dir / "app" / "__init__.py").exists()),
            ("brain/ package", (self.base_dir / "brain").is_dir()),
            ("state_engine/ package", (self.base_dir / "state_engine").is_dir()),
            ("hormones/ package", (self.base_dir / "hormones").is_dir()),
            ("memory/ package", (self.base_dir / "memory").is_dir()),
            ("config/ directory", (self.base_dir / "config").is_dir()),
            ("templates/ directory", (self.base_dir / "templates").is_dir()),
        ]
        config_files = [
            "config/settings.json",
            "config/controller_policy.json",
            "config/hormone_model.json",
            "config/affect_classifier.json",
            "config/hormone_style_map.json",
        ]
        for cf in config_files:
            path = self.base_dir / cf
            checks.append((f"{cf} readable", path.exists()))

        for label, passed in checks:
            if passed:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.warnings.append(f"{label}: MISSING")

        import_checks = [
            "fastapi", "uvicorn", "pydantic", "httpx", "jinja2", "sqlmodel",
        ]
        for mod_name in import_checks:
            try:
                __import__(mod_name)
                r.checks_passed += 1
            except ImportError:
                r.checks_failed += 1
                r.errors.append(f"Python dependency missing: {mod_name}")

        if r.errors:
            r.status = PhaseStatus.NO_GO_HARD
        elif r.checks_failed > 0:
            r.status = PhaseStatus.NO_GO_SOFT
        return r

    def _phase_endocrine(self) -> PhaseResult:
        r = PhaseResult(phase_id=1, name="ENDOCRINE CORE", status=PhaseStatus.GO)
        try:
            from hormones import HormoneSystem
            hs = HormoneSystem()
            state = hs.get_state()
            baseline = hs.baseline()
            expected_keys = {"dopamine", "serotonin", "cortisol", "oxytocin", "noradrenaline"}
            if set(state.keys()) == expected_keys:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append(f"Hormone keys mismatch: {set(state.keys())}")
            if set(baseline.keys()) == expected_keys:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append(f"Baseline keys mismatch: {set(baseline.keys())}")
            for name, val in state.items():
                if 0.0 <= val <= 100.0:
                    r.checks_passed += 1
                else:
                    r.checks_failed += 1
                    r.errors.append(f"{name} out of range: {val}")
            hs.apply_stimulus("reward")
            post = hs.get_state()
            if post["dopamine"] > state["dopamine"]:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.warnings.append("Stimulus response verification failed for dopamine")
            r.detail["initial_state"] = state
            r.detail["baseline"] = baseline
        except Exception as exc:
            r.status = PhaseStatus.NO_GO_HARD
            r.errors.append(str(exc))
        if r.errors:
            r.status = PhaseStatus.NO_GO_HARD
        return r

    def _phase_memory(self) -> PhaseResult:
        r = PhaseResult(phase_id=2, name="MEMORY STORES", status=PhaseStatus.GO)
        try:
            from memory import MemoryManager
            mm = MemoryManager()
            mm.record_event(
                content="boot_sequence_verification_probe",
                strength=0.1,
                mood="neutral",
                hormone_snapshot={"dopamine": 50, "serotonin": 50, "cortisol": 30, "oxytocin": 40, "noradrenaline": 45},
                endocrine_trace={},
            )
            summary = mm.summarize_recent()
            r.checks_passed += 1
            working = mm.working_snapshot()
            if isinstance(working, list):
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.warnings.append("working_snapshot returned non-list")
            r.detail["summary_length"] = len(summary)
            r.detail["working_count"] = len(working) if isinstance(working, list) else -1
        except Exception as exc:
            r.status = PhaseStatus.NO_GO_HARD
            r.errors.append(str(exc))
        return r

    def _phase_state_engine(self) -> PhaseResult:
        r = PhaseResult(phase_id=3, name="STATE ENGINE", status=PhaseStatus.GO)
        try:
            from state_engine import StateEngine
            se = StateEngine()
            state = se.get_state()
            if "mood" in state and "hormones" in state:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append(f"State missing keys: {list(state.keys())}")
            snapshot = se.snapshot()
            if isinstance(snapshot, dict) and "mood" in snapshot:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.warnings.append("snapshot() returned incomplete data")
            if se.hormone_system is not None:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append("hormone_system not bound")
            if se.memory_manager is not None:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append("memory_manager not bound")
            r.detail["initial_mood"] = state.get("mood")
        except Exception as exc:
            r.status = PhaseStatus.NO_GO_HARD
            r.errors.append(str(exc))
        return r

    def _phase_affect(self) -> PhaseResult:
        r = PhaseResult(phase_id=4, name="AFFECT LAYER", status=PhaseStatus.GO)
        try:
            from state_engine.affect import AffectState, TraitSnapshot, integrate_traits, traits_to_tags
            hormones = {"dopamine": 55, "serotonin": 55, "cortisol": 35, "oxytocin": 45, "noradrenaline": 48}
            affect = AffectState.from_hormones(hormones)
            r.checks_passed += 1
            vec = affect.as_normalized_vector()
            if len(vec) == 5:
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append(f"Normalized vector length: {len(vec)}")
            traits = integrate_traits(affect)
            if isinstance(traits, TraitSnapshot):
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.errors.append("integrate_traits did not return TraitSnapshot")
            tags = traits_to_tags(traits)
            r.checks_passed += 1
            r.detail["seed_traits"] = {
                "steadiness": round(traits.steadiness, 4),
                "curiosity": round(traits.curiosity, 4),
                "warmth": round(traits.warmth, 4),
                "tension": round(traits.tension, 4),
            }
            r.detail["seed_tags"] = list(tags)
        except Exception as exc:
            r.status = PhaseStatus.NO_GO_HARD
            r.errors.append(str(exc))
        return r

    def _phase_neural(self) -> PhaseResult:
        r = PhaseResult(phase_id=5, name="NEURAL CORE", status=PhaseStatus.GO)
        neural_checks = {
            "controller_policy": False,
            "hormone_model": False,
            "affect_classifier": False,
            "voice_guard": False,
            "intent_router": False,
            "reinforcement": False,
        }
        try:
            from brain.controller_policy import load_controller_policy
            cp_path = self.base_dir / "config" / "controller_policy.json"
            if cp_path.exists():
                policy = load_controller_policy(cp_path)
                neural_checks["controller_policy"] = policy is not None
                if policy is None:
                    r.warnings.append("controller_policy loaded as None (config may be empty)")
            else:
                r.warnings.append("controller_policy.json not found")
        except Exception as exc:
            r.warnings.append(f"controller_policy load: {exc}")

        try:
            from brain.hormone_model import load_model
            hm_path = self.base_dir / "config" / "hormone_model.json"
            if hm_path.exists():
                model = load_model(hm_path)
                neural_checks["hormone_model"] = model is not None
                if model is None:
                    r.warnings.append("hormone_model loaded as None")
            else:
                r.warnings.append("hormone_model.json not found")
        except Exception as exc:
            r.warnings.append(f"hormone_model load: {exc}")

        try:
            from brain.affect_classifier import AffectClassifier
            ac = AffectClassifier()
            neural_checks["affect_classifier"] = True
        except Exception as exc:
            r.warnings.append(f"affect_classifier init: {exc}")

        try:
            from brain.voice_guard import VoiceGuard
            vg = VoiceGuard()
            test_verdict = vg.evaluate("System boot verification text")
            neural_checks["voice_guard"] = hasattr(test_verdict, "flagged")
        except Exception as exc:
            r.warnings.append(f"voice_guard init: {exc}")

        try:
            from brain.intent_router import predict_intent
            pred = predict_intent("hello", context_summary="boot test")
            neural_checks["intent_router"] = hasattr(pred, "intent")
        except Exception as exc:
            r.warnings.append(f"intent_router: {exc}")

        try:
            from brain.reinforcement import ReinforcementTracker
            rt = ReinforcementTracker()
            neural_checks["reinforcement"] = True
        except Exception as exc:
            r.warnings.append(f"reinforcement tracker: {exc}")

        for name, passed in neural_checks.items():
            if passed:
                r.checks_passed += 1
            else:
                r.checks_failed += 1

        r.detail["neural_checks"] = {k: "GO" if v else "DEGRADED" for k, v in neural_checks.items()}
        if r.checks_failed > 3:
            r.status = PhaseStatus.NO_GO_HARD
        elif r.checks_failed > 0:
            r.status = PhaseStatus.NO_GO_SOFT
        return r

    def _phase_telemetry(self) -> PhaseResult:
        r = PhaseResult(phase_id=6, name="TELEMETRY BUS", status=PhaseStatus.GO)
        log_dirs = [
            self.base_dir / "logs",
            self.base_dir / "docs" / "logs",
            self.base_dir / "docs" / "logs" / "telemetry",
            self.base_dir / "docs" / "logs" / "webui",
            self.base_dir / "docs" / "corpus",
        ]
        for d in log_dirs:
            try:
                d.mkdir(parents=True, exist_ok=True)
                if d.exists() and d.is_dir():
                    r.checks_passed += 1
                else:
                    r.checks_failed += 1
                    r.errors.append(f"Failed to create: {d}")
            except Exception as exc:
                r.checks_failed += 1
                r.errors.append(f"mkdir {d}: {exc}")

        log_files = [
            "logs/sampling_snapshots.jsonl",
            "logs/reinforcement_metrics.jsonl",
            "logs/endocrine_turns.jsonl",
            "logs/hormone_trace.jsonl",
            "logs/affect_classifier.jsonl",
            "logs/affect_head_telemetry.jsonl",
        ]
        for lf in log_files:
            path = self.base_dir / lf
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.touch()
                r.checks_passed += 1
            except Exception as exc:
                r.checks_failed += 1
                r.warnings.append(f"telemetry file {lf}: {exc}")

        try:
            from app.telemetry import log_json_line, compose_live_status
            r.checks_passed += 1
        except ImportError as exc:
            r.checks_failed += 1
            r.errors.append(f"telemetry module import: {exc}")

        try:
            from app.affect_telemetry import log_affect_head_event
            r.checks_passed += 1
        except ImportError as exc:
            r.checks_failed += 1
            r.errors.append(f"affect_telemetry import: {exc}")

        if r.errors:
            r.status = PhaseStatus.NO_GO_HARD
        elif r.checks_failed > 0:
            r.status = PhaseStatus.NO_GO_SOFT
        return r

    def _phase_runtime(self) -> PhaseResult:
        r = PhaseResult(phase_id=7, name="RUNTIME WIRING", status=PhaseStatus.GO)
        try:
            from app.settings import RuntimeSettings
            settings = RuntimeSettings.load()
            r.checks_passed += 1
            r.detail["base_temperature"] = settings.base_temperature
            r.detail["base_top_p"] = settings.base_top_p
            r.detail["llm_endpoint"] = settings.llm_endpoint or "(none)"
            r.detail["llama_model_alias"] = settings.llama_model_alias
        except Exception as exc:
            r.checks_failed += 1
            r.errors.append(f"RuntimeSettings.load(): {exc}")

        try:
            from app.runtime import RuntimeState
            rs = RuntimeState()
            if hasattr(rs, "auth_history") and hasattr(rs, "session_counter"):
                r.checks_passed += 1
            else:
                r.checks_failed += 1
                r.warnings.append("RuntimeState missing expected attributes")
        except Exception as exc:
            r.checks_failed += 1
            r.errors.append(f"RuntimeState: {exc}")

        try:
            from app.sampling import sampling_params_from_hormones
            from app.controller import build_controller_feature_map
            from app.persona import build_persona_snapshot
            from app.chat_context import build_chat_context
            r.checks_passed += 1
        except ImportError as exc:
            r.checks_failed += 1
            r.warnings.append(f"Runtime module import: {exc}")

        if r.errors:
            r.status = PhaseStatus.NO_GO_HARD
        elif r.checks_failed > 0:
            r.status = PhaseStatus.NO_GO_SOFT
        return r

    def _phase_operational(self) -> PhaseResult:
        r = PhaseResult(phase_id=8, name="OPERATIONAL", status=PhaseStatus.GO)
        total_passed = sum(p.checks_passed for p in self.manifest.phases)
        total_failed = sum(p.checks_failed for p in self.manifest.phases)
        hard_failures = sum(1 for p in self.manifest.phases if p.status == PhaseStatus.NO_GO_HARD)
        soft_failures = sum(1 for p in self.manifest.phases if p.status == PhaseStatus.NO_GO_SOFT)

        r.detail["total_checks_passed"] = total_passed
        r.detail["total_checks_failed"] = total_failed
        r.detail["hard_failures"] = hard_failures
        r.detail["soft_failures"] = soft_failures
        r.detail["readiness_ratio"] = round(total_passed / max(1, total_passed + total_failed), 4)

        if hard_failures > 0:
            r.status = PhaseStatus.NO_GO_HARD
            r.errors.append(f"{hard_failures} phase(s) had hard failures")
        elif soft_failures > 0:
            r.status = PhaseStatus.NO_GO_SOFT
            r.warnings.append(f"{soft_failures} phase(s) in degraded mode")
            r.checks_passed += 1
        else:
            r.checks_passed += 1

        return r

    def _persist_manifest(self) -> None:
        try:
            manifest_path = self.base_dir / "logs" / "boot_manifest.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(self.manifest.summary_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to persist boot manifest: %s", exc)


def run_boot_sequence(base_dir: Path | None = None) -> BootManifest:
    """Public entry point: run the full boot sequence and return the manifest."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent
    seq = BootSequence(base_dir)
    return seq.execute()


__all__ = [
    "BootSequence",
    "BootManifest",
    "PhaseResult",
    "PhaseStatus",
    "run_boot_sequence",
]
