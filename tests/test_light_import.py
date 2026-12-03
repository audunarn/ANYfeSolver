"""Opt-in light package import (ANYfem shell-axes child): default unchanged, light mode fails closed.

Each check runs in a fresh interpreter (``_light_import_probe.py``): the import
mode is fixed by the first ``import anyfesolver`` of a process.

The audit that no allowlisted module runs without a completion it needs:

* write audit (one eager process, object identities): no other module rebinds
  or adds a global of an audited module, a class attribute of its classes, an
  item of its module-level containers or an attribute of its module-level
  objects after the module's own import;
* each audited module imported alone in a light process has the same
  fingerprint (globals; functions by code; solver classes by namespace) as
  under the eager import;
* every other package module, and every root name defined there, is refused
  with the typed ``LightImportRefusal``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from anyfesolver._light_import import LIGHT_IMPORT_ENV, LIGHT_IMPORT_VALUE, LIGHT_MODULES, LightImportRefusal

ROOT = Path(__file__).resolve().parents[1]
PROBE = Path(__file__).resolve().with_name("_light_import_probe.py")

#: Modules whose import-time completion lives in another module (measured
#: 2026-12-01): the light mode must refuse them, never run them unguarded.
COUPLED = (
    "anyfesolver.prepared_static",  # execution guard installed by prepared_static_response
    "anyfesolver.prepared_static_response",
    "anyfesolver.nonlinear_performance",  # functions rebound when nonlinear_performance_bootstrap loads
    "anyfesolver.nonlinear_performance_bootstrap",
    "anyfesolver._stiffened_shell_b2_assembly_diagnostics",  # writes schema tables at import
    "anyfesolver._ge_beam3_g6_domain",  # writes parity dispositions at import
    "anyfesolver.general_contact",
    "anyfesolver.stiffened_shell",
)


def _probe(mode, directory, light, argument=None):
    env = {k: v for k, v in os.environ.items() if k != LIGHT_IMPORT_ENV}
    if light is not None:
        env[LIGHT_IMPORT_ENV] = light
    # the parent's import path (src, packages/results/src, ...) so the child
    # resolves the same modules (Codex r2 of 2026-12-01)
    env["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry and Path(entry).is_dir())
    env["PYTHONHASHSEED"] = "0"  # set iteration order is per process otherwise
    out = Path(directory) / f"{mode}-{argument or ''}-{light!r}.json".replace(" ", "_").replace("'", "")
    command = [sys.executable, str(PROBE), mode, str(out)] + ([argument] if argument else [])
    subprocess.run(command, env=env, check=True, timeout=600)
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def eager_fingerprints(tmp_path_factory):
    return _probe("eager", tmp_path_factory.mktemp("eager"), None)["fingerprints"]


def test_name_table_is_generated_from_the_eager_init():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "generate_light_names.py"), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "value", [None, "", "1", "true", "AXES-CHILD-V1", " axes-child-v1", "axes-child-v1 ", "axes-child-v2"]
)
def test_default_import_is_the_eager_import(value, tmp_path):
    report = _probe("default", tmp_path, value)
    assert report["light"] is False
    assert report["finder"] is False
    assert report["getattr_module"] == "anyfesolver"  # the eager __getattr__ (general contact, stiffened_shell)
    assert report["all_matches"]
    assert report["unbound"] == [] and report["different"] == []  # every eager root name bound, same object
    assert report["lazy_unbound"] == []  # general contact / stiffened_shell stay lazy as before
    assert report["modules"] > 200


def test_light_import_resolves_root_names_or_refuses(tmp_path):
    report = _probe("default", tmp_path, LIGHT_IMPORT_VALUE)
    assert report["light"] is True and report["finder"] is True
    assert report["getattr_module"] == "anyfesolver._light_import"
    assert report["all_matches"]
    refusals = _probe("refusals", tmp_path, LIGHT_IMPORT_VALUE)
    # every package module outside the audited list (from the source tree,
    # modules inside refused packages included) refuses with the typed error
    assert len(refusals["modules"]) > 400
    assert set(refusals["modules"].values()) == {"refused"}
    assert any(name.startswith("anyfesolver.general_contact.") for name in refusals["modules"])
    assert refusals["modules"].get("anyfesolver.shell_formulations") == "refused"  # namespace package
    for module in COUPLED:
        assert refusals["modules"].get(module) == "refused", module
        assert module not in LIGHT_MODULES
    # every root name either resolves (from an audited module) or refuses; never another error
    assert set(refusals["roots"].values()) <= {"resolved", "refused"}
    for name in ("FEMesh", "QUALIFIED_Q4_FORMULATION_ID", "S3_V2D_FORMULATION_ID"):
        assert refusals["roots"][name] == "resolved"
    assert set(refusals["loaded"]) <= LIGHT_MODULES


#: Closure-held containers other modules legitimately fill after the owning
#: module's import: the authority epoch's registries (each module subscribes its
#: own callbacks; their content is compared light vs eager below) and the
#: process's own ``sys.modules``.
EXPECTED_WRITES = {
    "anyfesolver._qualified_authority_epoch": [
        "('closure', '_PROTECT_TYPE_ENTRIES', 'protected_type_entries')",
        "('closure', '_WATCH_MODULE', 'module_subscribers')",
        "('closure', '_WATCH_MODULE', 'tracked_module_types')",
        "('closure', '_WATCH_TYPE', 'type_subscribers')",
    ],
    "anyfesolver.e4_pl_s3_state": ["('closure', '_require_exact_numpy_runtime_module_identity', 'sys_modules')"],
}


def test_no_module_installs_anything_into_an_audited_module(tmp_path):
    assert _probe("writes", tmp_path, None)["changes"] == EXPECTED_WRITES


def test_authority_registries_are_the_same_in_light_and_eager_processes(tmp_path):
    eager = _probe("registry", tmp_path, None)
    light = _probe("registry", tmp_path, LIGHT_IMPORT_VALUE)
    assert eager["light"] is False and light["light"] is True
    assert eager["registry"]["module_subscribers"]  # not vacuous
    assert light["registry"] == eager["registry"]


def test_write_audit_sees_an_installed_guard(tmp_path):
    changes = _probe("writes", tmp_path, None, "anyfesolver.prepared_static")["changes"]
    assert changes == {
        **EXPECTED_WRITES,
        "anyfesolver.prepared_static": [
            "('global', '_RESPONSE_EXECUTION_GUARD')",
            "('items', '_RESPONSE_EXECUTION_GUARD')",
        ],
    }


@pytest.mark.parametrize("module", sorted(LIGHT_MODULES - {"anyfesolver"}))
def test_audited_module_alone_in_a_light_process_has_the_eager_state(module, tmp_path, eager_fingerprints):
    light = _probe("single", tmp_path, LIGHT_IMPORT_VALUE, module)
    assert set(light["loaded"]) <= LIGHT_MODULES
    left, right = eager_fingerprints[module], light["fingerprints"][module]
    differing = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
    assert not differing, (module, differing)


@pytest.mark.parametrize("order", ["light", "light-reversed"])
def test_all_audited_modules_together_have_the_eager_state(order, tmp_path, eager_fingerprints):
    light = _probe(order, tmp_path, LIGHT_IMPORT_VALUE)
    assert set(light["loaded"]) == LIGHT_MODULES
    for module in sorted(LIGHT_MODULES - {"anyfesolver"}):  # the package itself is lazy by design
        left, right = eager_fingerprints[module], light["fingerprints"][module]
        differing = sorted(k for k in set(left) | set(right) if left.get(k) != right.get(k))
        assert not differing, (module, differing)


def test_fingerprint_sees_an_installed_guard_and_a_wrapper(tmp_path):
    report = _probe("control", tmp_path, None)
    assert report["guard"] != ["NoneType", "None"]  # installed by prepared_static_response
    # a guard wrapper that copies the wrapped method's qualname still differs (Codex r2)
    assert report["inner"] is not None
    assert report["method"] != report["inner"]


@pytest.mark.parametrize("light", [None, LIGHT_IMPORT_VALUE])
def test_reload_keeps_the_first_import_mode(light, tmp_path):
    report = _probe("reload", tmp_path, light)
    assert report["after"] is report["first"] is (light is not None)
    assert report["prepared_static"] == ("LightImportRefusal" if light else "ok")


@pytest.mark.parametrize("light", [None, LIGHT_IMPORT_VALUE])
def test_exception_fallbacks_do_not_absorb_a_refusal(light, tmp_path):
    """Codex r3 of 2026-12-01: the batched Q4 formation predictor imports an
    unlisted module inside ``except Exception``; with an ImportError refusal a
    light process silently predicted no batch (c7299e2b6 returned False)."""

    report = _probe("q4predict", tmp_path, light)
    assert report["outcome"] == ("LightImportRefusal" if light else "True")


def test_refusal_is_typed_and_not_caught_by_exception_fallbacks():
    exc = LightImportRefusal("anyfesolver.prepared_static")
    assert isinstance(exc, BaseException) and not isinstance(exc, Exception)
    assert exc.code == "LIGHT_IMPORT_MODULE_NOT_AUDITED"
    assert exc.name == "anyfesolver.prepared_static"
    assert "anyfesolver.prepared_static" in str(exc)
    import pickle

    copy = pickle.loads(pickle.dumps(exc))
    assert type(copy) is LightImportRefusal and copy.name == exc.name and str(copy) == str(exc)
