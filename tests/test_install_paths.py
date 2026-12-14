"""Installed use: config and keys come from ~/.autononymous, never from the
install folder or from whatever repo the agent is opened in."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import yaml

import config
from settings_panel import save_config_value

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def code_dir(tmp_path, monkeypatch):
    """Pretend config.py lives in tmp/code (no config.yaml beside it yet), with a fresh home."""
    monkeypatch.delenv("AI_AGENT_CONFIG", raising=False)
    monkeypatch.setattr(config, "__file__", str(tmp_path / "code" / "config.py"))
    monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
    (tmp_path / "code").mkdir()
    return tmp_path / "code"


def test_env_var_wins(tmp_path, monkeypatch):
    target = tmp_path / "custom.yaml"
    monkeypatch.setenv("AI_AGENT_CONFIG", str(target))
    assert config.resolve_config_path() == target.resolve()


def test_source_checkout_uses_the_config_beside_the_code(code_dir):
    (code_dir / "config.yaml").write_text("mode: coding\n", encoding="utf-8")
    assert config.resolve_config_path() == (code_dir / "config.yaml").resolve()


def test_install_falls_back_to_home_before_it_exists(code_dir, tmp_path):
    assert config.resolve_config_path() == (tmp_path / "home" / "config.yaml").resolve()


def test_config_in_the_working_directory_is_not_read(code_dir, tmp_path, monkeypatch):
    repo = tmp_path / "someone-elses-repo"
    repo.mkdir()
    (repo / "config.yaml").write_text("mode: their-own-setting\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    assert config.resolve_config_path() == (tmp_path / "home" / "config.yaml").resolve()


def test_home_env_local_fills_only_missing_keys(code_dir, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env.local").write_text(
        "AUTONONYMOUS_TEST_NEW=from-home\nAUTONONYMOUS_TEST_SET=from-home\n", encoding="utf-8"
    )
    monkeypatch.setenv("AUTONONYMOUS_TEST_SET", "real")
    os.environ.pop("AUTONONYMOUS_TEST_NEW", None)
    try:
        config.load_config(project_root=tmp_path)
        assert os.environ["AUTONONYMOUS_TEST_NEW"] == "from-home"
        assert os.environ["AUTONONYMOUS_TEST_SET"] == "real"
    finally:
        os.environ.pop("AUTONONYMOUS_TEST_NEW", None)


def test_settings_save_creates_the_home_folder(tmp_path):
    target = tmp_path / "home" / "config.yaml"
    save_config_value(target, "mode", "coding")
    assert yaml.safe_load(target.read_text(encoding="utf-8")) == {"mode": "coding"}


def test_launcher_runs_the_bare_module_names(monkeypatch):
    """Console scripts must not load modules a second time as autononymous.<name>."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(
        "autononymous", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    assert sys.path[0] == str(ROOT)
    monkeypatch.setattr(sys, "argv", ["autononymous", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        package.main_cli()
    assert exit_info.value.code == 0
    assert not any(name.startswith("autononymous.") for name in sys.modules)
