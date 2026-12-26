"""`afk-agents update`: every outside effect (network, subprocess, the daemon's status
socket) is replaced, so these drive the real decision flow."""
import subprocess
import urllib.error

import pytest

from companion import cli, single_instance, updater


class Recorder:
    def __init__(self, fail_on: str | None = None):
        self.commands: list[list[str]] = []
        self.output: list[str] = []
        self.fail_on = fail_on

    def run(self, command):
        self.commands.append(list(command))
        return 1 if self.fail_on and self.fail_on in " ".join(command) else 0

    def echo(self, text):
        self.output.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.output)


def _update(recorder, *, have="0.3.0", latest="0.3.1", to=None, check=False, force=False, dry=False, sessions=0,
            install="pip", running=False, got="same", **_):
    return updater.run_update(
        to=to, check_only=check, force=force, dry_run=dry,
        read_status=lambda: sessions, run=recorder.run, fetch_latest=lambda: latest,
        current=lambda: have, echo=recorder.echo, install=install, is_running=lambda: running,
        on_disk=lambda _install: (to or latest).lstrip("v") if got == "same" else got,
    )


@pytest.fixture(autouse=True)
def linux_with_systemd(monkeypatch):
    monkeypatch.setattr(updater, "_have", lambda command: command in ("systemctl", "brew", "launchctl"))
    monkeypatch.setattr(updater.sys, "platform", "linux")


def test_versions_compare_numerically_not_as_text():
    assert updater.parse_version("v0.10.0") > updater.parse_version("0.9.9")
    with pytest.raises(updater.UpdateError):
        updater.parse_version("main")


def test_already_current_does_nothing():
    rec = Recorder()
    assert _update(rec, have="0.3.1", latest="0.3.1") == 0
    assert rec.commands == []
    assert "Already up to date" in rec.text


def test_a_newer_local_version_is_not_downgraded():
    rec = Recorder()
    assert _update(rec, have="0.4.0", latest="0.3.1") == 0
    assert rec.commands == []


def test_check_only_reports_and_changes_nothing():
    rec = Recorder()
    assert _update(rec, check=True) == 0
    assert rec.commands == []
    assert "0.3.1" in rec.text


def test_a_pip_install_upgrades_then_restarts_the_systemd_user_service():
    rec = Recorder()
    assert _update(rec) == 0
    upgrade, restart = rec.commands
    assert upgrade[1:4] == ["-m", "pip", "install"] and upgrade[-1].endswith("@v0.3.1")
    assert restart == ["systemctl", "--user", "restart", "afk-agents"]
    assert "Updated to 0.3.1" in rec.text


@pytest.mark.parametrize("codex_installed, wanted", [(True, "afk-agents[codex] @ git+"), (False, "afk-agents @ git+")])
def test_a_pip_upgrade_keeps_codex_support_if_it_was_installed(monkeypatch, codex_installed, wanted):
    monkeypatch.setattr(updater.importlib.util, "find_spec", lambda name: object() if codex_installed else None)
    rec = Recorder()
    assert _update(rec, install="pip") == 0
    assert rec.commands[0][-1].startswith(wanted)


def test_homebrew_installs_upgrade_and_restart_through_brew():
    rec = Recorder()
    assert _update(rec, install="homebrew") == 0
    assert rec.commands == [
        ["brew", "update"],
        ["brew", "upgrade", "afk-agents"],
        ["brew", "services", "restart", "afk-agents"],
    ]


def test_running_sessions_block_the_update_unless_forced():
    rec = Recorder()
    assert _update(rec, sessions=2) == 1
    assert rec.commands == []
    assert "cut off 2 sessions" in rec.text and "--force" in rec.text
    assert "end them" not in rec.text  # an ended session can never be continued

    forced = Recorder()
    assert _update(forced, sessions=2, force=True) == 0
    assert len(forced.commands) == 2


def test_a_stopped_daemon_does_not_block_the_update():
    rec = Recorder()
    assert _update(rec, sessions=None, running=False) == 0
    assert len(rec.commands) == 2


def test_a_running_daemon_that_does_not_answer_may_have_sessions_so_the_update_needs_force():
    rec = Recorder()
    assert _update(rec, sessions=None, running=True) == 1
    assert rec.commands == []
    assert "did not say" in rec.text and "--force" in rec.text

    forced = Recorder()
    assert _update(forced, sessions=None, running=True, force=True) == 0
    assert len(forced.commands) == 2


def test_whether_the_daemon_runs_is_read_from_its_lock(monkeypatch, tmp_path):
    config_path = str(tmp_path / "session_registry.db")
    monkeypatch.setattr(updater, "DEFAULT_SESSION_REGISTRY_PATH", config_path)

    def update():
        return updater.run_update(
            to=None, check_only=False, force=False, dry_run=True, read_status=lambda: None, fetch_latest=lambda: "0.3.1",
            current=lambda: "0.3.0", echo=lambda text: None, install="pip",
        )

    lock = single_instance.hold(config_path, wait=False)
    assert update() == 1
    lock.close()
    assert update() == 0


def test_a_failed_upgrade_never_restarts_the_running_version():
    rec = Recorder(fail_on="pip install")
    assert _update(rec) == 1
    assert len(rec.commands) == 1
    assert "unchanged" in rec.text


def test_an_upgrade_that_changed_nothing_is_not_called_an_update():
    """`brew upgrade` succeeds when its formula still names the old version."""
    rec = Recorder()
    assert _update(rec, install="homebrew", got="0.3.0") == 1
    assert "still has 0.3.0" in rec.text
    assert "Updated" not in rec.text
    assert ["brew", "services", "restart", "afk-agents"] not in rec.commands


def test_an_upgrade_whose_result_cannot_be_read_is_taken_at_its_word():
    rec = Recorder()
    assert _update(rec, install="homebrew", got=None) == 0
    assert "Updated to 0.3.1" in rec.text


@pytest.mark.parametrize(
    "listed, version",
    [("afk-agents 0.9.10 0.9.9\n", "0.9.10"), ("afk-agents 0.9.11_1\n", "0.9.11"), ("", None), ("afk-agents HEAD-1a2b\n", None)],
)
def test_the_version_homebrew_has_is_the_newest_it_lists(monkeypatch, listed, version):
    monkeypatch.setattr(
        updater.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=listed)
    )
    assert updater.version_on_disk("homebrew") == version


def test_a_failed_restart_says_to_restart_by_hand():
    rec = Recorder(fail_on="systemctl")
    assert _update(rec) == 1
    assert "Restart the companion yourself" in rec.text


def test_when_nothing_known_runs_the_service_it_says_to_restart_by_hand(monkeypatch):
    monkeypatch.setattr(updater, "_have", lambda command: False)
    rec = Recorder()
    assert _update(rec) == 0
    assert len(rec.commands) == 1
    assert "Restart the companion yourself" in rec.text


def test_dry_run_prints_the_commands_and_runs_none():
    rec = Recorder()
    assert _update(rec, dry=True) == 0
    assert rec.commands == []
    assert "$ " in rec.text and "systemctl" in rec.text


def test_to_pins_a_pip_install_to_that_version_even_when_it_is_older():
    rec = Recorder()
    assert _update(rec, have="0.3.1", to="v0.3.0") == 0
    assert rec.commands[0][-1].endswith("@v0.3.0")


def test_to_is_refused_for_homebrew():
    with pytest.raises(updater.UpdateError, match="--to only works with a pip install"):
        _update(Recorder(), install="homebrew", to="0.3.0")


def test_a_failed_version_lookup_is_a_plain_message(monkeypatch):
    def offline(*_args, **_kwargs):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(updater.urllib.request, "urlopen", offline)
    with pytest.raises(updater.UpdateError, match="Could not look up the newest version"):
        updater.fetch_latest_version()


def test_the_update_check_reads_releases_from_the_renamed_public_repo(monkeypatch):
    """Read the repo directly rather than through GitHub's redirect from the old name."""
    requested = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"tag_name": "v0.7.0"}'

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return _Response()

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen)
    assert updater.fetch_latest_version() == "0.7.0"
    assert requested == ["https://api.github.com/repos/Wadosmp4/homebrew-afk-agents/releases/latest"]


def test_the_installed_version_is_read_from_the_afk_agents_package(monkeypatch):
    monkeypatch.setattr(updater.importlib.metadata, "version", lambda name: {"afk-agents": "0.7.0"}[name])
    assert updater.installed_version() == "0.7.0"


def test_a_launchd_install_is_restarted_by_its_afk_agents_label(monkeypatch):
    monkeypatch.setattr(updater, "_have", lambda command: command == "launchctl")
    assert updater.restart_command("pip", platform="darwin", uid=501) == [
        "launchctl", "kickstart", "-k", "gui/501/com.afkagents.companion",
    ]


def test_homebrew_is_recognised_by_its_cellar_path():
    assert updater.detect_install("/opt/homebrew/Cellar/afk-agents/0.3.0/libexec/bin/python", "/x") == "homebrew"
    assert updater.detect_install("/home/me/.afk-agents/bin/python", "/home/me/.afk-agents") == "pip"


def test_the_cli_passes_its_flags_through_and_exits_nonzero_when_the_user_must_act(monkeypatch):
    seen = {}

    def fake_run_update(**kwargs):
        seen.update(kwargs)
        return 1

    monkeypatch.setattr(cli.updater, "run_update", fake_run_update)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["update", "--check", "--force", "--to", "0.3.0", "--dry-run"])
    assert exit_info.value.code == 1
    assert (seen["check_only"], seen["force"], seen["to"], seen["dry_run"]) == (True, True, "0.3.0", True)


def test_the_cli_prints_an_update_error_without_a_traceback(monkeypatch, capsys):
    def boom(**_kwargs):
        raise updater.UpdateError("Could not look up the newest version (offline).")

    monkeypatch.setattr(cli.updater, "run_update", boom)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["update"])
    assert exit_info.value.code == 1
    assert "Could not look up" in capsys.readouterr().err
