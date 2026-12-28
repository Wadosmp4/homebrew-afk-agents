"""When a card may name a file by its path from the project's folder on: only when it surely lies in there."""
import os

import pytest

from companion.shown_calls import LEADS_TO, beside, shown_input


@pytest.fixture
def project(tmp_path):
    root = tmp_path.resolve() / "app"
    (root / "src").mkdir(parents=True)
    (root / "src" / "login.ts").write_text("x")
    return root


def said(tool, tool_input, project):
    return beside(tool, shown_input(tool, tool_input, str(project)), str(project))


@pytest.mark.parametrize("tool, name", [("Edit", "file_path"), ("Write", "file_path"), ("Read", "file_path"), ("NotebookEdit", "notebook_path")])
def test_the_project_is_named_beside_a_request_about_a_file(project, tool, name):
    assert said(tool, {name: str(project / "src" / "login.ts")}, project) == {"project_folder": str(project)}
    # One that is still to be written, and one that lies elsewhere: which file is where the phone sees for itself.
    assert said(tool, {name: str(project / "src" / "new.ts")}, project) == {"project_folder": str(project)}
    assert said(tool, {name: "/etc/hosts"}, project) == {"project_folder": str(project)}


def test_nothing_is_said_beside_what_has_no_file_that_was_looked_at(project):
    for tool, tool_input in [
        ("Bash", {"command": "ls"}),
        ("mcp__files__write", {"file_path": str(project / "a")}),
        ("Edit", {"file_path": 7}),
        ("Edit", {}),
        ("Edit", "text"),
        (None, {"file_path": str(project / "a")}),
    ]:
        assert said(tool, tool_input, project) == {}


def test_a_project_folder_that_is_a_link_is_not_named(project, tmp_path):
    link = tmp_path.resolve() / "short"
    link.symlink_to(project)
    assert said("Edit", {"file_path": str(link / "src" / "login.ts")}, link) == {}
    # A folder above it is enough.
    (tmp_path.resolve() / "up").symlink_to(tmp_path.resolve())
    above = tmp_path.resolve() / "up" / "app"
    assert said("Edit", {"file_path": str(above / "src" / "login.ts")}, above) == {}


def test_a_file_that_leads_elsewhere_is_told_apart_from_the_others(project, tmp_path):
    (tmp_path / "secret").write_text("x")
    (project / "notes.md").symlink_to(tmp_path / "secret")
    call = {"file_path": str(project / "notes.md")}
    assert LEADS_TO in shown_input("Edit", call, str(project))
    assert said("Edit", call, project) == {"project_folder": str(project)}
    # The card was made before the link: nothing on it says where the file leads now.
    assert beside("Edit", call, str(project)) == {}


@pytest.mark.parametrize("folder", [None, "", "/", "app", "/tmp/../tmp", "/tmp/", "C:\\Users\\me\\app"])
def test_a_folder_that_says_nothing_is_not_named(folder):
    assert beside("Edit", {"file_path": f"{folder}/a.py"}, folder) == {}


def test_a_file_nobody_could_look_at_names_no_project(project, monkeypatch):
    def fails(path, *args, **kwargs):
        if "login" in str(path):
            raise OSError("too many levels of links")
        return real(path, *args, **kwargs)

    real = os.path.realpath
    monkeypatch.setattr("companion.shown_calls.os.path.realpath", fails)
    assert said("Edit", {"file_path": str(project / "src" / "login.ts")}, project) == {}


def test_each_file_of_a_change_by_codex_is_looked_at(project, tmp_path):
    changes = [
        {"path": str(project / "src" / "login.ts"), "kind": "update", "diff": "+a"},
        {"path": str(project / "old.ts"), "kind": "delete", "diff": ""},
        {"path": str(project / "a.ts"), "kind": "update", "diff": "+a", "move_to": str(project / "b.ts")},
    ]
    assert beside("ApplyPatch", {"changes": changes}, str(project)) == {"project_folder": str(project)}
    (project / "b.ts").symlink_to(tmp_path / "secret")
    assert beside("ApplyPatch", {"changes": changes}, str(project)) == {}
    changes[2]["move_leads_to"] = str(tmp_path / "secret")
    assert beside("ApplyPatch", {"changes": changes}, str(project)) == {"project_folder": str(project)}


def test_a_file_named_from_another_folder_than_the_shown_one_says_where_it_is(project):
    """`README.md` from a folder below the project would look like the one of the project itself."""
    below = str(project / "src")
    assert shown_input("Edit", {"file_path": "README.md"}, below, runs_in=below)[LEADS_TO] == f"{below}/README.md"
    assert LEADS_TO not in shown_input("Edit", {"file_path": "README.md"}, below)
    assert LEADS_TO not in shown_input("Edit", {"file_path": f"{below}/README.md"}, below, runs_in=below)
