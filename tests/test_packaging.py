"""The companion is packaged from two parallel pyproject.toml files: the repo root's (for `pip install .` in the
monorepo) and companion/'s own (what the exported public repo and the Homebrew formula build from). `pip install`
never reads one from the other, so they must be kept identical by hand - and the release steps say "bump both".
This fails the moment they disagree, instead of a user noticing that `update` keeps offering the version they
already have."""
import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _project(path: pathlib.Path) -> dict:
    return tomllib.loads(path.read_text())["project"]


def test_the_two_companion_pyproject_files_agree_on_name_version_and_dependencies():
    root = _project(ROOT / "pyproject.toml")
    companion = _project(ROOT / "companion" / "pyproject.toml")

    for key in ("name", "version", "requires-python", "dependencies", "optional-dependencies", "scripts"):
        assert root.get(key) == companion.get(key), f"pyproject.toml and companion/pyproject.toml differ on {key!r}"
