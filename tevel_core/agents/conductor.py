"""
ConductorAgent — orchestrates pipeline steps, handles retries, builds trace.
"""
from __future__ import annotations
import traceback
from datetime import datetime, timezone
from typing import Any, Callable

from tevel_core.agents.base import AgentBase
from tevel_core.db.models import Run
from tevel_core.storage.database import get_db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConductorAgent(AgentBase):
    name = "conductor"

    def __init__(self, db=None, llm=None):
        super().__init__(db or get_db(), llm)

    def run_pipeline(
        self,
        mode: str,
        steps: list[tuple[str, Callable[[], Any]]],
        run: Run | None = None,
    ) -> dict[str, Any]:
        """
        Execute a list of (step_name, callable) sequentially.
        Returns {run_id, mode, trace, status, output_of_last_step}.
        """
        if run is None:
            run = Run(mode=mode)
        run.status = "running"
        self.db.insert_run(run)

        trace: dict[str, Any] = {}
        last_output: Any = None

        for step_name, fn in steps:
            step_trace: dict[str, Any] = {"started_at": _now()}
            try:
                self.log.info("Step: %s", step_name)
                result = fn()
                step_trace["status"] = "ok"
                step_trace["summary"] = _summarise(result)
                last_output = result
            except Exception as e:
                step_trace["status"] = "error"
                step_trace["error"] = str(e)
                step_trace["traceback"] = traceback.format_exc()[-800:]
                self.log.error("Step %s failed: %s", step_name, e)
                trace[step_name] = step_trace
                run.status = "failed"
                run.finished_at = _now()
                run.trace = trace
                self.db.update_run(run)
                raise RuntimeError(f"Pipeline failed at step '{step_name}': {e}") from e
            finally:
                step_trace["finished_at"] = _now()
                trace[step_name] = step_trace

        run.status = "done"
        run.finished_at = _now()
        run.trace = trace
        self.db.update_run(run)

        return {
            "run_id": run.run_id,
            "mode": mode,
            "status": "done",
            "trace": trace,
            "result": last_output,
        }


def _summarise(obj: Any) -> Any:
    """Safe trace summary — redact large text, keep counts."""
    if isinstance(obj, dict):
        return {k: _summarise(v) for k, v in list(obj.items())[:10]}
    if isinstance(obj, list):
        return f"list[{len(obj)}]"
    if isinstance(obj, str) and len(obj) > 200:
        return obj[:200] + "..."
    return obj
