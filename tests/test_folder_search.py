"""Finding a folder by name for the new-session sheet."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from companion.actions.projects import ACTIONS, MAX_FOLDER_QUERY_LENGTH
from companion.folder_search import find_folders


def _tree(root, *paths):
    for path in paths:
        (root / path).mkdir(parents=True, exist_ok=True)


def _paths(result):
    return [f["path"] for f in result["folders"]]


def test_a_folder_is_found_by_part_of_its_name(tmp_path):
    _tree(tmp_path, "Projects/videosec-monorepo-main", "Projects/other", "Documents/notes")

    result = find_folders("monorepo", str(tmp_path))

    assert _paths(result) == [str(tmp_path / "Projects/videosec-monorepo-main")]
    assert result["folders"][0]["name"] == "videosec-monorepo-main"
    assert result["truncated"] is False


def test_every_word_must_be_in_the_folder_name_in_any_order_and_case(tmp_path):
    _tree(tmp_path, "Projects/VideoSec-Monorepo-Main", "Projects/videosec-docs", "Projects/main")

    assert _paths(find_folders("main videosec", str(tmp_path))) == [str(tmp_path / "Projects/VideoSec-Monorepo-Main")]


def test_a_word_in_a_parent_name_does_not_list_every_folder_under_it(tmp_path):
    _tree(tmp_path, "work/app/src", "work/app/docs")

    assert _paths(find_folders("app", str(tmp_path))) == [str(tmp_path / "work/app")]


def test_exact_names_come_first_then_git_repositories_then_shallower_folders(tmp_path):
    _tree(
        tmp_path,
        "a/b/c/api-old",
        "x/api-service/.git",
        "api",
        "deep/one/api-notes",
    )

    paths = _paths(find_folders("api", str(tmp_path)))

    assert paths[0] == str(tmp_path / "api")
    assert paths[1] == str(tmp_path / "x/api-service")
    assert paths.index(str(tmp_path / "deep/one/api-notes")) < paths.index(str(tmp_path / "a/b/c/api-old"))
    assert find_folders("api", str(tmp_path))["folders"][1]["git"] is True


def test_hidden_dependency_and_system_folders_are_not_searched(tmp_path):
    _tree(
        tmp_path,
        ".cache/myapp",
        "proj/node_modules/myapp",
        "Library/myapp",
        "proj/myapp",
    )

    assert _paths(find_folders("myapp", str(tmp_path))) == [str(tmp_path / "proj/myapp")]


def test_an_unreadable_folder_is_skipped_and_the_rest_still_found(tmp_path):
    _tree(tmp_path, "locked/inner-wanted", "open/wanted")
    (tmp_path / "locked").chmod(0)
    try:
        assert _paths(find_folders("wanted", str(tmp_path))) == [str(tmp_path / "open/wanted")]
    finally:
        (tmp_path / "locked").chmod(0o755)


def test_the_search_stops_at_its_time_limit_and_says_so(tmp_path):
    _tree(tmp_path, "a/b/c/d/wanted")
    ticks = iter(range(100))

    result = find_folders("wanted", str(tmp_path), time_budget=2, clock=lambda: next(ticks))

    assert result == {"folders": [], "truncated": True}


def test_depth_and_result_count_are_limited(tmp_path):
    _tree(tmp_path, "1/2/3/too-deep-match", *[f"many/match-{i}" for i in range(5)])

    assert _paths(find_folders("too-deep", str(tmp_path), max_depth=3)) == []
    assert len(find_folders("match", str(tmp_path), max_results=3)["folders"]) == 3


def test_an_empty_query_finds_nothing_without_walking(tmp_path):
    _tree(tmp_path, "anything")

    assert find_folders("   ", str(tmp_path)) == {"folders": [], "truncated": False}


class _Socket:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))


def _run_action(action, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = _Socket()
    ctx = SimpleNamespace(config=SimpleNamespace(device_token="dev-token"))
    asyncio.run(ACTIONS["find_folders"](ctx, ws, action))
    [message] = ws.sent
    return message


def test_the_action_answers_with_the_matches_and_the_request_id(monkeypatch, tmp_path):
    _tree(tmp_path, "Projects/videosec-monorepo-main")

    message = _run_action({"kind": "find_folders", "query": "videosec", "request_id": "r-7"}, monkeypatch, tmp_path)

    assert message["token"] == "dev-token"
    event = message["event"]
    assert (event["session_id"], event["type"], event["transient"]) == ("_folders", "folder_search", True)
    assert event["data"]["request_id"] == "r-7"
    assert event["data"]["query"] == "videosec"
    assert [f["path"] for f in event["data"]["folders"]] == [str(tmp_path / "Projects/videosec-monorepo-main")]


@pytest.mark.parametrize("query", [None, 42, ["a"]])
def test_a_malformed_query_answers_with_nothing_found(query, monkeypatch, tmp_path):
    _tree(tmp_path, "anything")

    message = _run_action({"kind": "find_folders", "query": query, "request_id": 5}, monkeypatch, tmp_path)

    assert message["event"]["data"]["folders"] == []
    assert message["event"]["data"]["request_id"] is None


def test_an_overlong_query_is_cut_to_the_limit(monkeypatch, tmp_path):
    seen = {}

    def fake_find(query):
        seen["query"] = query
        return {"folders": [], "truncated": False}

    monkeypatch.setattr("companion.actions.projects.folder_search.find_folders", fake_find)
    _run_action({"kind": "find_folders", "query": "x" * 5000, "request_id": "r"}, monkeypatch, tmp_path)

    assert len(seen["query"]) == MAX_FOLDER_QUERY_LENGTH
