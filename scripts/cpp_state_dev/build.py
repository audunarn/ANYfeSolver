"""Build the development-only ``_state_walk`` extension outside the source tree.

Invocation (one supervised compile)::

    python -B scripts/cpp_state_dev/build.py --output-dir C:/some/fresh/dir

``--output-dir`` must not exist or must be empty, and must not be inside the
repository.  Intermediates go to ``<out>/tmp`` and the extension to
``<out>/lib``; put ``<out>/lib`` on ``PYTHONPATH`` to import ``_state_walk``.
Requires CPython 3.14 with the GIL enabled and a C++17 compiler.
"""

from __future__ import annotations

import argparse
from contextlib import chdir
import hashlib
import json
import os
import platform
import shutil
import sys
import sysconfig
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = HERE / "_state_walk.cpp"


def _identity(path: Path) -> dict[str, str]:
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _build(out: Path) -> None:
    # Run from the fresh directory so setuptools cannot pick up the solver's
    # pyproject.toml, setup.cfg or existing build products.
    import setuptools
    from setuptools.command.build_ext import build_ext

    source = _identity(SOURCE)
    commands = []

    class RecordedBuild(build_ext):
        def build_extensions(self):
            # Newer setuptools uses call() instead of spawn(). Intercept only
            # this compiler, after it has added platform and Python flags.
            compiler = self.compiler
            method = "call" if hasattr(compiler, "call") else "spawn"
            run = getattr(compiler, method)

            def record(cmd, *args, **kwargs):
                argv = [os.fsdecode(arg) for arg in cmd]
                tool = shutil.which(argv[0])
                if not tool:
                    raise RuntimeError(f"cannot identify build tool {argv[0]!r}")
                entry = {"tool": _identity(Path(tool).resolve()), "argv": argv}
                # MSVC can remove a temporary linker response file on return.
                if compiler.compiler_type == "msvc" and len(argv) == 2 and argv[1].startswith("@"):
                    entry["response"] = Path(argv[1][1:]).read_text(encoding="utf-16")
                commands.append(entry)
                return run(cmd, *args, **kwargs)

            with patch.object(compiler, method, record):
                super().build_extensions()

    msvc = sys.platform == "win32"
    extension = setuptools.Extension(
        "_state_walk",
        sources=[str(SOURCE)],
        language="c++",
        extra_compile_args=["/std:c++17", "/O2"] if msvc else ["-std=c++17", "-O2"],
    )
    setuptools.setup(
        name="state_walk_dev",
        version="0",
        ext_modules=[extension],
        cmdclass={"build_ext": RecordedBuild},
        script_args=["-q", "build_ext", "--build-lib", "lib", "--build-temp", "tmp"],
    )
    binary = out / "lib" / ("_state_walk" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not binary.is_file() or len(commands) < 2 or source != _identity(SOURCE):
        raise RuntimeError("missing build evidence or source changed during compilation")
    manifest = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": sysconfig.get_platform(),
        "os": platform.platform(),
        "setuptools": setuptools.__version__,
        "source": source,
        "extension": _identity(binary),
        "commands": commands,
        "msvc_options": {k: os.environ[k] for k in ("CL", "_CL_", "LINK", "_LINK_")
                         if msvc and k in os.environ},
    }
    (out / "build.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    out = parser.parse_args(argv).output_dir.resolve()

    if sys.version_info[:2] != (3, 14):
        raise SystemExit("CPython 3.14 is required")
    if sysconfig.get_config_var("Py_GIL_DISABLED") or not sys._is_gil_enabled():
        raise SystemExit("a GIL build is required (free-threaded CPython is excluded)")
    if out == REPO or REPO in out.parents:
        raise SystemExit("output directory must be outside the repository")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("output directory must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    with chdir(out):
        _build(out)
    print(f"Build recorded in {out / 'build.json'}. Set PYTHONPATH={out / 'lib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
