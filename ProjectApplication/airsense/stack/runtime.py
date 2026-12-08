"""The OpenMP runtime XGBoost needs for the stacked forecaster.

On macOS without Homebrew's ``libomp`` XGBoost cannot load, although
scikit-learn's wheel ships the runtime. The loader reads
``DYLD_FALLBACK_LIBRARY_PATH`` only at start-up, so the CLI restarts
itself once with it set.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REEXEC_GUARD = "AIRSENSE_OPENMP_REEXEC"
FALLBACK_VARIABLE = "DYLD_FALLBACK_LIBRARY_PATH"
# what the loader uses when the variable is unset
DEFAULT_FALLBACK = "/usr/local/lib:/usr/lib"
SYSTEM_LIBOMP: tuple[str, ...] = (
    "/opt/homebrew/opt/libomp/lib/libomp.dylib",
    "/usr/local/opt/libomp/lib/libomp.dylib",
    "/usr/local/lib/libomp.dylib",
)


class StackUnavailable(RuntimeError):
    """The stacked forecaster cannot be served."""


def bundled_openmp_dir() -> Path | None:
    """Folder of scikit-learn's bundled OpenMP runtime, if any."""
    spec = importlib.util.find_spec("sklearn")
    if spec is None or spec.origin is None:
        return None
    folder = Path(spec.origin).resolve().parent / ".dylibs"
    return folder if (folder / "libomp.dylib").exists() else None


def openmp_environment(
    environ: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Variables for XGBoost to find OpenMP; None when not needed."""
    env = os.environ if environ is None else environ
    if sys.platform != "darwin" or any(
        Path(p).exists() for p in SYSTEM_LIBOMP
    ):
        return None
    if importlib.util.find_spec("xgboost") is None:
        return None
    folder = bundled_openmp_dir()
    if folder is None:
        return None
    current = env.get(FALLBACK_VARIABLE, "")
    if str(folder) in current.split(":"):
        return None
    return {
        FALLBACK_VARIABLE: ":".join([str(folder), current or DEFAULT_FALLBACK])
    }


def restart_with_openmp() -> None:
    """Restart once with the OpenMP fallback path where it is needed.

    Call it before anything imports XGBoost.
    """
    if os.environ.get(REEXEC_GUARD):
        return
    extra = openmp_environment()
    if not extra:
        return
    env = {**os.environ, **extra, REEXEC_GUARD: "1"}
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


def shell_assignments() -> str:
    """``NAME='value'`` pairs to put before a command (may be empty)."""
    import shlex

    extra = openmp_environment() or {}
    return " ".join(
        f"{name}={shlex.quote(value)}" for name, value in extra.items()
    )


def require_xgboost() -> None:
    try:
        import xgboost  # noqa: F401
    except ImportError as exc:
        raise StackUnavailable(
            "xgboost is not installed: install the project's 'ml' extra "
            "(uv sync --extra ml)"
        ) from exc
    except Exception as exc:  # XGBoostError: the native library did not load
        extra = openmp_environment()
        hint = (
            f"start Python with {shell_assignments()} in front of the command "
            "(`airsense serve`, `airsense stack` and `make test` do this "
            "for you), or install libomp"
            if extra
            else "install an OpenMP runtime (macOS: libomp)"
        )
        raise StackUnavailable(
            f"xgboost cannot load its native library; {hint}"
        ) from exc


if __name__ == "__main__":
    print(shell_assignments())
