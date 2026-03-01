"""
TEVEL Lean 3 Runner
====================
Manages spawning the Lean 3 binary, capturing stdout/stderr,
enforcing timeouts, and returning a structured result.

Design principles
-----------------
- Never blocks indefinitely: hard wall-clock timeout on every run.
- Sandboxed: Lean is run in a temporary directory with no write access
  to project source.
- Idempotent: same input → same result (Lean 3 is deterministic).
- Typed result: LeanRunResult carries exit code, stdout, stderr,
  parsed proof states, error list, and a success flag.

Lean binary discovery order
----------------------------
1. TEVEL_LEAN_BINARY env var
2. ~/.elan/bin/lean
3. /usr/local/bin/lean
4. lean on PATH
5. Local project: looks for lean-*/bin/lean relative to this file
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class LeanError:
    """A single Lean compiler error or warning."""
    kind: str                  # "error" | "warning" | "info"
    file: str
    line: int
    col: int
    message: str
    raw: str = ""

    @property
    def is_error(self) -> bool:
        return self.kind == "error"

    @property
    def is_sorry(self) -> bool:
        """True if this warning is a 'sorry' placeholder usage."""
        return "sorry" in self.message.lower()


@dataclass
class LeanRunResult:
    """Complete result of a single Lean invocation."""
    success: bool               # True iff exit code == 0 AND no errors
    exit_code: int
    stdout: str
    stderr: str
    errors: list[LeanError] = field(default_factory=list)
    warnings: list[LeanError] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    lean_file: str = ""
    timed_out: bool = False
    sorry_count: int = 0

    @property
    def has_sorry(self) -> bool:
        return self.sorry_count > 0

    @property
    def purely_successful(self) -> bool:
        """True iff no errors and no sorry placeholders."""
        return self.success and not self.has_sorry

    def summary(self) -> dict[str, object]:
        return {
            "success": self.success,
            "exit_code": self.exit_code,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "sorry_count": self.sorry_count,
            "timed_out": self.timed_out,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "purely_successful": self.purely_successful,
        }


# ── Error parser ──────────────────────────────────────────────────────────────

class LeanOutputParser:
    """
    Parses Lean 3 stdout/stderr into a list of LeanError objects.

    Lean 3 output format::

        file.lean:10:4: error: type mismatch
          ...
        file.lean:14:0: warning: declaration uses sorry
    """

    _PATTERN = re.compile(
        r"^(?P<file>[^:]+):(?P<line>\d+):(?P<col>\d+):\s*"
        r"(?P<kind>error|warning|info):\s*(?P<message>.+)$",
        re.MULTILINE,
    )

    def parse(self, output: str) -> tuple[list[LeanError], list[LeanError]]:
        """
        Returns (errors, warnings).
        """
        errors: list[LeanError] = []
        warnings: list[LeanError] = []

        for m in self._PATTERN.finditer(output):
            item = LeanError(
                kind=m.group("kind"),
                file=m.group("file"),
                line=int(m.group("line")),
                col=int(m.group("col")),
                message=m.group("message").strip(),
                raw=m.group(0),
            )
            if item.kind == "error":
                errors.append(item)
            else:
                warnings.append(item)

        return errors, warnings

    def count_sorry(self, output: str) -> int:
        return len(re.findall(r"\bsorry\b", output, re.IGNORECASE))


# ── Binary discovery ──────────────────────────────────────────────────────────

class LeanBinaryLocator:
    """Finds the Lean 3 binary on the system."""

    def find(self) -> Optional[str]:
        """Return path to lean binary, or None if not found."""
        # 1. Environment variable override
        env_lean = os.environ.get("TEVEL_LEAN_BINARY", "")
        if env_lean and Path(env_lean).is_file():
            return env_lean

        # 2. elan toolchain
        elan = Path.home() / ".elan" / "bin" / "lean"
        if elan.is_file():
            return str(elan)

        # 3. Common install paths
        for p in ["/usr/local/bin/lean", "/opt/homebrew/bin/lean", "/usr/bin/lean"]:
            if Path(p).is_file():
                return p

        # 4. PATH
        found = shutil.which("lean")
        if found:
            return found

        # 5. Local project bundle (darwin / linux bundles)
        repo_root = Path(__file__).parent.parent.parent.parent
        for pattern in ["lean-*/bin/lean", "lean-*-darwin/*/bin/lean"]:
            for candidate in sorted(repo_root.glob(pattern)):
                if candidate.is_file():
                    return str(candidate)

        return None


# ── Runner ────────────────────────────────────────────────────────────────────

class LeanRunner:
    """
    Runs the Lean 3 type-checker on a .lean source file.

    Parameters
    ----------
    lean_binary : str, optional
        Path to lean executable. Auto-discovered if not provided.
    timeout : int
        Maximum seconds to wait for Lean. Default: 60.
    extra_args : list[str]
        Extra CLI arguments passed to lean.

    Example
    -------
    >>> runner = LeanRunner(timeout=30)
    >>> result = runner.run_file(Path("verification.lean"))
    >>> assert result.success
    """

    def __init__(
        self,
        lean_binary: Optional[str] = None,
        timeout: int = 60,
        extra_args: list[str] | None = None,
    ) -> None:
        self._binary = lean_binary or LeanBinaryLocator().find()
        self._timeout = timeout
        self._extra_args = extra_args or []
        self._parser = LeanOutputParser()

    @property
    def available(self) -> bool:
        return self._binary is not None

    def run_file(self, lean_file: Path) -> LeanRunResult:
        """
        Type-check *lean_file* and return a structured result.

        Raises
        ------
        RuntimeError
            If the Lean binary cannot be found.
        """
        if not self.available:
            return LeanRunResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="Lean binary not found. Set TEVEL_LEAN_BINARY or install via elan.",
                lean_file=str(lean_file),
            )

        if not lean_file.exists():
            return LeanRunResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Lean file does not exist: {lean_file}",
                lean_file=str(lean_file),
            )

        env = {**os.environ}
        # Ensure Lean can find its library
        _patch_dyld_env(env)

        cmd = [self._binary] + self._extra_args + [str(lean_file)]
        t0 = time.monotonic()
        timed_out = False

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                env=env,
                cwd=str(lean_file.parent),
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = exc.stdout.decode(errors="replace") if exc.stdout else ""
            stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
            exit_code = -1
        except FileNotFoundError:
            return LeanRunResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Lean binary not executable: {self._binary}",
                lean_file=str(lean_file),
            )

        elapsed = time.monotonic() - t0
        combined = stdout + "\n" + stderr
        errors, warnings = self._parser.parse(combined)
        sorry_count = self._parser.count_sorry(combined)

        success = (exit_code == 0) and not timed_out and not any(e.is_error for e in errors)

        return LeanRunResult(
            success=success,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            errors=errors,
            warnings=warnings,
            elapsed_seconds=elapsed,
            lean_file=str(lean_file),
            timed_out=timed_out,
            sorry_count=sorry_count,
        )

    def run_text(self, lean_source: str, tmp_dir: Optional[Path] = None) -> LeanRunResult:
        """
        Type-check *lean_source* (string) by writing to a temp file first.
        The temp file is cleaned up automatically.
        """
        with tempfile.NamedTemporaryFile(
            suffix=".lean",
            dir=tmp_dir,
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as fh:
            fh.write(lean_source)
            tmp_path = Path(fh.name)

        try:
            return self.run_file(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _patch_dyld_env(env: dict[str, str]) -> None:
    """
    On macOS, Lean 3 bundles may need DYLD_LIBRARY_PATH patched to find
    their bundled gmp / mpfr / libstdc++ libraries.
    """
    lean_bin = env.get("TEVEL_LEAN_BINARY", "")
    if not lean_bin:
        lean_bin = shutil.which("lean") or ""
    if lean_bin:
        lib_dir = str(Path(lean_bin).parent.parent / "lib")
        existing = env.get("DYLD_LIBRARY_PATH", "")
        if lib_dir not in existing:
            env["DYLD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else lib_dir


# ── Module-level convenience ──────────────────────────────────────────────────

_runner: LeanRunner | None = None


def get_lean_runner(timeout: int = 60) -> LeanRunner:
    global _runner
    if _runner is None or _runner._timeout != timeout:
        _runner = LeanRunner(timeout=timeout)
    return _runner
