"""The Homebrew formula installs only the packages pyproject.toml lists, so a subpackage missing from that list
installs fine and then fails on its first import on the user's computer."""
from __future__ import annotations

import tomllib
from pathlib import Path

COMPANION = Path(__file__).resolve().parent.parent


def _subpackages() -> set[str]:
    return {
        "companion." + init.parent.name
        for init in COMPANION.glob("*/__init__.py")
        if init.parent.name != "tests"
    }


def test_every_subpackage_is_packaged_for_the_standalone_install():
    listed = tomllib.loads((COMPANION / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
    assert _subpackages() | {"companion"} <= set(listed)


def test_the_root_pyproject_packages_the_same_subpackages():
    listed = tomllib.loads((COMPANION.parent / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
    assert _subpackages() | {"companion"} <= set(listed)


def test_both_pyprojects_carry_the_same_version():
    root = tomllib.loads((COMPANION.parent / "pyproject.toml").read_text())["project"]["version"]
    standalone = tomllib.loads((COMPANION / "pyproject.toml").read_text())["project"]["version"]
    assert root == standalone


def test_the_homebrew_service_is_given_homebrews_folders():
    """launchd's own PATH has none of them, and Claude Code may be installed there."""
    formula = (COMPANION.parent / "Formula" / "afk-agents.rb").read_text()
    assert "environment_variables PATH: std_service_path_env" in formula.partition("service do")[2]
