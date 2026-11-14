"""Regression tests for the ``restrict_to_project`` knob.

The bug these lock down: containment was enforced by three independent layers,
and only one of them read the config value.

1. ``ProjectTools._resolve_path``       - honoured the flag
2. ``ToolPermissions.is_path_allowed``  - was hardcoded ``True`` in Agent
3. ``_path_permission`` (registry)      - denied unconditionally

So ``restrict_to_project: false`` in config.yaml was parsed, displayed by
``--config``, documented - and had no observable effect, because layer 3
overrode the other two. These tests assert on the *observed effect* (did the
file appear?) rather than on message text, because the earlier suite checked
only that a refusal string was absent and passed while the handler never ran.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_agent(project_root, restrict: bool, tools_restrict: bool | None = None):
    """An Agent over ``project_root`` with an explicit containment setting.

    ``tools_restrict`` defaults to the same value as ``restrict``; pass it
    explicitly to exercise the case where the tools layer disagrees.
    """
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    if tools_restrict is None:
        tools_restrict = restrict
    tools = ProjectTools(
        project_root=project_root,
        command_timeout=5,
        restrict_to_project=tools_restrict,
    )
    return Agent(
        model=ModelClient(model_name="deepseek:deepseek-chat", timeout=5),
        tools=tools,
        compact_threshold=0,
        restrict_to_project=restrict,
    )


@pytest.fixture()
def inside(tmp_path):
    return tmp_path


@pytest.fixture()
def outside(tmp_path_factory):
    """A real directory that is *not* under the project root."""
    return tmp_path_factory.mktemp("outside")


# ---------------------------------------------------------------------------
# The knob is wired through every layer
# ---------------------------------------------------------------------------


def test_restrict_flag_reaches_all_three_layers(inside):
    """One setting must be visible to all layers, not just the tools layer."""
    agent = build_agent(inside, restrict=True)

    assert agent.restrict_to_project is True
    assert agent.tools.restrict_to_project is True
    assert agent.permission_checker.permissions.restrict_to_project is True


def test_permission_layer_reads_the_flag_instead_of_hardcoding_true(inside):
    """The exact bug: Agent hardcoded restrict_to_project=True."""
    agent = build_agent(inside, restrict=False)

    assert agent.permission_checker.permissions.restrict_to_project is False


def test_registry_per_tool_check_obeys_the_flag(inside):
    """Layer 3 denied unconditionally, which made the config value inert."""
    allowed = build_agent(inside, restrict=False)
    denied = build_agent(inside, restrict=True)

    tool_allowed = allowed.tool_registry.get("write_file")
    tool_denied = denied.tool_registry.get("write_file")

    target = str(inside.parent / "somewhere_else.txt")
    from core.tool_def import PermissionDecision

    # restrict=False -> the per-tool check must not deny.
    decision = tool_allowed.permission({"path": target})
    assert not decision.denied, "per-tool containment ignored restrict_to_project=False"

    # restrict=True -> it must deny a path outside the root.
    decision = tool_denied.permission({"path": target})
    assert decision.denied


# ---------------------------------------------------------------------------
# Observed effect: the file is actually written, or actually refused
# ---------------------------------------------------------------------------


def test_restricted_agent_refuses_outside_path_and_writes_nothing(inside, outside):
    agent = build_agent(inside, restrict=True)
    target = outside / "escape.txt"

    result = agent._execute_tool_inner(
        "write_file", {"path": str(target), "content": "nope"}
    )

    assert "Permission denied" in result
    assert not target.exists(), "restricted agent wrote outside the project root"


def test_unrestricted_agent_writes_outside_path(inside, outside):
    """The whole point of restrict_to_project=False: the write must land."""
    agent = build_agent(inside, restrict=False)
    target = outside / "allowed.txt"

    result = agent._execute_tool_inner(
        "write_file", {"path": str(target), "content": "landed"}
    )

    assert "Permission denied" not in result, result
    assert target.exists(), "unrestricted agent did not write the file"
    assert target.read_text() == "landed"


# ---------------------------------------------------------------------------
# Relative paths must mean "relative to the project", not to the CWD
# ---------------------------------------------------------------------------


def test_relative_path_resolves_against_project_root_not_cwd(inside):
    """Layers 2 and 3 used different bases for the same argument.

    is_path_allowed resolved "a.txt" against the process CWD while
    _path_permission resolved it against project_root, so the two layers could
    disagree whenever the agent's project was not the launch directory.
    """
    agent = build_agent(inside, restrict=True)

    result = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x"})

    assert "Permission denied" not in result, result
    assert (inside / "a.txt").exists(), "relative path did not resolve to the project"


def test_traversal_out_of_the_root_is_still_denied(inside):
    """Lifting containment must not be the only thing keeping traversal out."""
    agent = build_agent(inside, restrict=True)

    result = agent._execute_tool_inner(
        "write_file", {"path": "../escape.txt", "content": "x"}
    )

    assert "Permission denied" in result
    assert not (inside.parent / "escape.txt").exists()


# ---------------------------------------------------------------------------
# Differing values between Agent and its (typically shared) ProjectTools
# ---------------------------------------------------------------------------


def test_tools_layer_stricter_than_agent_fails_closed(inside, outside):
    """ProjectTools is shared across sessions, so its value can differ.

    The disagreement must fail closed: the stricter layer wins. Note this is
    the *only* inconsistent combination that is safe, which is why the
    ProjectTools default is True.
    """
    agent = build_agent(inside, restrict=False, tools_restrict=True)
    target = outside / "blocked.txt"

    result = agent._execute_tool_inner(
        "write_file", {"path": str(target), "content": "x"}
    )

    assert "Refusing to access a path outside the project root" in result
    assert not target.exists()


def test_project_tools_defaults_to_containment():
    """The fallback default must be the safe one.

    It used to default False while the enforcing layer was hardcoded True,
    which is what made the YAML key look functional.
    """
    from tools import ProjectTools

    assert ProjectTools(project_root=".").restrict_to_project is True
