import json

import pytest

from anyfesolver import __version__, create_shell_element
from anyfesolver.mcp_provider import provider


@pytest.fixture
def session():
    made = provider().open({})
    yield made
    made.close()


def test_status_reports_the_installed_solver(session):
    result = session.call("status", {})
    assert result["version"] == __version__
    assert "displacement" in result["result_quantity_ids"]
    assert isinstance(result["optional"]["pardiso"]["installed"], bool)
    json.dumps(result, allow_nan=False)


def test_element_types_match_the_elements_and_page(session):
    everything = session.call("element_types", {})
    assert everything["total"] == len(everything["items"]) == 13
    page = session.call("element_types", {"limit": 2, "offset": 1})
    assert page["items"] == everything["items"][1:3]
    detail = session.call("element_types", {"element": "shell-s3-e4-pl-v2d"})
    direct = create_shell_element(1, [1, 2, 3], "m", reference_normal=(0.0, 0.0, 1.0))
    assert detail["class"] == type(direct).__name__
    assert detail["capability_matrix"] == dict(direct.capability_matrix())
    ge = session.call("element_types", {"element": "beam-b3-ge"})
    assert "current_state_modal" in ge["capability_gaps"]
    json.dumps(everything, allow_nan=False)


def test_capabilities_are_listed_without_solving(session, monkeypatch):
    from anyfesolver import production_readiness

    def refuse(*args, **kwargs):
        raise AssertionError("verification must not run")

    monkeypatch.setattr(production_readiness, "run_beam_shell_verification", refuse)
    result = session.call("capabilities", {"limit": 2})
    assert result["total"] > 2 and len(result["items"]) == 2
    assert result["items"][0]["status"] == "not_evaluated" and result["items"][0]["limitations"]


@pytest.mark.parametrize(("name", "arguments", "code"), [
    ("element_types", {"element": "solid-c3d8"}, "UNKNOWN_ELEMENT"),
    ("status", {"no_such_argument": 1}, "BAD_ARGUMENTS"),
    ("capabilities", {"limit": True}, "BAD_ARGUMENTS"),
])
def test_refusals(session, name, arguments, code):
    with pytest.raises(Exception) as caught:
        session.call(name, arguments)
    assert caught.value.code == code


def test_conforms():
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

    assert check_target("solver", "anyfesolver.mcp_provider:provider") == []


def test_status_reports_a_jit_disabled_in_numba(session, monkeypatch):
    numba = pytest.importorskip("numba")
    monkeypatch.setattr(numba.config, "DISABLE_JIT", 1)
    jit = session.call("status", {})["jit"]
    assert jit == {"enabled": False, "backend": "python", "disabled_reason": "numba_disable_jit"}
