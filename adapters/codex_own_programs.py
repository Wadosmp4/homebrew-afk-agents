"""Which hooks and MCP servers of the person's may run a program that lies in the project.

With "Ask me" and a sandbox that lets Codex change the project's files, it may change such a program without asking, and
the program then runs outside the sandbox. So a session with these two leaves it out. With read-only or full access each
change is asked.

An entry stays only when its form is known here and what it starts lies outside the project. A program that is not known
stays as well, unless its words name something of the project. It goes by what the settings say. A program outside that starts
or loads one inside is not seen.

A server that stays is started in an empty folder outside the project where that is possible: many a program loads what it
finds in the folder it is started in, as an `.npmrc`, a `.venv` or a Python file with the name of a library.

The forms are in the tables of test_codex_own_programs.py, each with an example of how people have it."""
from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from ..shell_words import commands_in
from .codex_approvals import ASK_ME, FULL_ACCESS, READ_ONLY

# Codex keeps itself out of these two, also where it may change everything else.
_KEPT_FROM_CODEX = (".git", ".codex")
_MOST_LINKS = 40


def changes_go_unasked(mode: str, sandbox: Optional[str]) -> bool:
    return mode == ASK_ME and sandbox not in (READ_ONLY, FULL_ACCESS)


@dataclass
class Found:
    """What is left out, by the names the chat uses."""

    servers: list[str] = field(default_factory=list)
    hooks: list[str] = field(default_factory=list)
    plugins: list[str] = field(default_factory=list)
    hook_keys: list[str] = field(default_factory=list)
    # A hook of an organisation, which a session cannot leave out.
    fixed_hook: Optional[str] = None
    # Where a server that stays would look first. Nothing lies there yet.
    looked_for: frozenset[str] = frozenset()
    # The servers that are started in this folder instead of the project.
    moved: list[str] = field(default_factory=list)
    start_in: Optional[str] = None

    def names(self) -> dict[str, list[str]]:
        every = {"servers": self.servers, "hooks": self.hooks, "plugins": self.plugins}
        return {kind: names for kind, names in every.items() if names}


def find(
    project: str,
    servers: Mapping[str, Any],
    hooks: Iterable[Mapping[str, Any]],
    plugin_servers: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    start_in: Optional[str] = None,
) -> Found:
    """`project` is the folder of the session, in which Codex starts all of them, unless `start_in` is there for those that
    can do without it. Reads the disk."""
    found, later = Found(start_in=start_in), set()
    for name, server in servers.items():
        if not isinstance(server, Mapping) or server.get("enabled") is False:
            continue
        looked_for: set[str] = set()
        if not _server_stays(server, project, looked_for):
            found.servers.append(name)
        elif start_in is not None and _can_start_elsewhere(server, project, start_in):
            found.moved.append(name)
        else:
            later |= looked_for
    for plugin, server in plugin_servers:
        if plugin not in found.plugins and not _server_stays(server, project, later):
            found.plugins.append(plugin)
    for hook in hooks:
        if hook.get("enabled") is False or not isinstance(hook.get("command"), str):
            continue
        look = _Look(project, {**os.environ, **_plugin_folder(hook)}, waits=False)
        if look.line_stays(hook["command"], project):
            continue
        name = hook["eventName"][:1].upper() + hook["eventName"][1:]
        if hook.get("isManaged"):
            found.fixed_hook = name
            continue
        found.hook_keys.append(hook["key"])
        if name not in found.hooks:
            found.hooks.append(name)
    found.looked_for = frozenset(later)
    return found


def _server_stays(server: Mapping[str, Any], project: str, later: set[str]) -> bool:
    command = server.get("command")
    if not isinstance(command, str):
        return True  # reached by its address
    own = server.get("env") if isinstance(server.get("env"), Mapping) else {}
    own = {name: value for name, value in own.items() if isinstance(value, str)}
    folder = server.get("cwd") if isinstance(server.get("cwd"), str) else ""
    look = _Look(project, {**os.environ, **own}, waits=True)
    where = os.path.join(project, os.path.expanduser(folder))
    words = [_Word(word) for word in (command, *(server.get("args") or [])) if isinstance(word, str)]
    if any(look.loads_more(name, value, where) for name, value in own.items()) or not look.stays(words, where):
        return False
    later.update(look.looked_for)
    return True


_AN_ENDING = re.compile(r"\.[A-Za-z]\w{0,9}$")


def _can_start_elsewhere(server: Mapping[str, Any], project: str, folder: str) -> bool:
    """Only when nothing it is told goes by the folder it is started in. Codex does not tell a server which project it is
    for, so it would work on the wrong one without a word."""
    if not isinstance(server.get("command"), str) or server.get("cwd") or _Look(project, os.environ, waits=True)._holds(folder):
        return False
    args = [word for word in server.get("args") or [] if isinstance(word, str)]
    own = server.get("env") if isinstance(server.get("env"), Mapping) else {}
    # The name of a module has dots like that of a file.
    told = [word for before, word in zip([server["command"], *args], args) if before != "-m"]
    for word in (*told, *(value for value in own.values() if isinstance(value, str))):
        for piece in [] if "://" in word else re.split(r"[\s=,:\"']+", word):
            if re.match(r"\.\.?(/|$)", piece):
                return False
            if not piece or piece[0] in "/~-@${[":
                continue
            if _AN_ENDING.search(piece) or os.path.lexists(os.path.join(project, piece)):
                return False
    return _server_stays({**server, "cwd": folder}, project, set())


def _plugin_folder(hook: Mapping[str, Any]) -> dict[str, str]:
    """A plugin's hook names its own folder by a variable."""
    folder = hook.get("sourcePath") if hook.get("pluginId") else None
    while isinstance(folder, str) and len(folder) > 1:
        folder = os.path.dirname(folder)
        if any(os.path.isdir(os.path.join(folder, own)) for own in (".codex-plugin", ".claude-plugin", ".cursor-plugin")):
            return {f"{whose}PLUGIN_ROOT": folder for whose in ("", "CODEX_", "CLAUDE_", "CURSOR_")}
    return {}


class _Word(str):
    """`sure` is False when the shell fills something in that cannot be known here."""

    sure = True

    @classmethod
    def of(cls, text: str, sure: bool) -> "_Word":
        word = cls(text)
        word.sure = sure
        return word


# -- options -------------------------------------------------------------------------------------------------------------

FLAG = "flag"  # stands alone
DATA = "data"  # has a value that runs nothing
PLACE = "place"  # the value is a file or folder whose code is run or loaded
NAMED = "named"  # the value is a package by its name, or a PLACE
FOLDER = "folder"  # the value is the folder to work in
OWN = "own"  # the value is the folder whose needs are installed
LAST_PLACE = "last place"  # a PLACE, and what follows belongs to it
CODE, LINE, MODULE = "code", "line", "module"  # the value is a text to run, a line for a shell, a module's name
LAST_CODE = "last code"  # the same, and what follows belongs to the program
APART = "apart"  # a flag: does not look in the working folder
_ALONE = (FLAG, APART)
_ENDS = (LINE, MODULE, LAST_CODE, LAST_PLACE)

Options = Mapping[str, str]


def _of(kind: str, names: str) -> dict[str, str]:
    return dict.fromkeys(names.split(), kind)


def _read(words: Sequence[_Word], known: Options) -> Optional[tuple[list[tuple[str, _Word]], list[_Word]]]:
    """(the options with what each is, the words from the first plain one on). None for an option that is not known: what
    it does nobody can say, nor whether the next word belongs to it. A name that ends in `*` stands for all that begin so."""
    found: list[tuple[str, _Word]] = []
    at = 0
    while at < len(words):
        word = words[at]
        at += 1
        if word == "--":
            return found, list(words[at:])
        if not word.startswith("-") or word == "-":
            return found, list(words[at - 1 :])
        name, equals, value = word.partition("=")
        kind = known.get(name) or next((k for n, k in known.items() if n.endswith("*") and name.startswith(n[:-1])), None)
        if kind is None and not name.startswith("--"):
            # `-yq`, `-lc 'line'`, and `-r./x`: several letters in one word, the last with its value.
            kind, equals = known.get(word[:2]), ""
            letters = word[1:]
            while kind in _ALONE and len(letters) > 1:
                found.append((kind, word))
                letters = letters[1:]
                kind = known.get(f"-{letters[0]}")
            if kind is not None and kind not in _ALONE and len(letters) > 1:
                equals, value = "=", letters[1:].removeprefix("=")
        if kind is None:
            return None
        if kind in _ALONE:
            found.append((kind, word))
            continue
        if equals:
            given = _Word.of(value, word.sure)
        elif at < len(words):
            given, at = words[at], at + 1
        else:
            return None
        found.append((kind, given))
        if kind in _ENDS:
            return found, list(words[at:])
    return found, []


_NPX = _of(FLAG, "-y --yes -q --quiet --silent -s --no-install --prefer-offline --prefer-online --offline --ignore-scripts --no --bun -b") | _of(
    NAMED, "-p --package") | _of(DATA, "--registry --loglevel --cache") | _of(FOLDER, "--prefix")
_UVX = _of(
    FLAG, "-q --quiet -v --verbose --isolated --offline --no-cache -n --refresh --reinstall -U --upgrade --native-tls --no-config --no-progress "
    "--no-python-downloads --managed-python --no-managed-python --no-index --no-build --no-binary --system-site-packages --no-env-file",
) | _of(NAMED, "--from --with -w --spec") | _of(PLACE, "--with-editable --with-requirements --constraints -c --overrides --env-file --config-file") | _of(
    DATA, "-p --python --python-preference --index-url -i --extra-index-url --index --default-index --prerelease --resolution --link-mode "
    "--refresh-package --upgrade-package -P --exclude-newer --cache-dir --color --index-strategy --keyring-provider --pip-args --fetch-python --backend",
) | _of(FOLDER, "--directory") | _of(OWN, "--project")
_UV_RUN = {**_UVX, **_of(FLAG, "--frozen --locked --no-sync --active --all-extras --no-dev --only-dev --dev --no-editable --exact --all-groups"), **_of(
    APART, "--script -s --no-project"), **_of(DATA, "--extra --group --no-group --only-group --package --no-extra"), **_of(MODULE, "-m --module")}
_PYTHON = _of(FLAG, "-u -B -E -s -S -O -OO -q -v -b -d -i -x") | _of(APART, "-I -P") | _of(DATA, "-W -X --check-hash-based-pycs") | {
    "-m": MODULE, "-c": LAST_CODE}
_NODE = _of(
    FLAG, "--no-* --trace-* --enable-source-maps --experimental-* --max-old-space-size --max-semi-space-size --expose-gc --stack-size --inspect* "
    "--preserve-symlinks* --use-* --input-type --disable-* --throw-deprecation --stack-trace-limit --title --abort-on-uncaught-exception",
) | _of(DATA, "-C --conditions --icu-data-dir --dns-result-order") | _of(
    NAMED, "-r --require --import --loader --experimental-loader") | _of(LAST_CODE, "-e --eval -p --print -pe") | _of(
    PLACE, "--env-file --env-file-if-exists")
_DENO = _of(
    FLAG, "-A --allow-* --deny-* -R -W -N -E -S -q --quiet --no-* --node-modules-dir --unstable* --cached-only --reload -r --frozen --inspect* --v8-flags "
    "--check --watch*",
) | _of(DATA, "--lock --seed --location --cert") | _of(PLACE, "--import-map -c --config --preload --env-file") | _of(LAST_CODE, "-e --eval")
_BUN = _of(FLAG, "--smol --silent -b --bun --hot --watch --no-* --inspect* -i --prefer-offline") | _of(NAMED, "-r --preload --require --import") | _of(
    DATA, "--port") | _of(PLACE, "--env-file") | _of(FOLDER, "--cwd") | _of(LAST_CODE, "-e --eval -p --print")
_PERL = _of(FLAG, "-w -W -n -p -l -a -s -T -t -X -0 -i") | _of(DATA, "-F") | _of(PLACE, "-I") | _of(CODE, "-e -E") | _of(DATA, "-M -m")
_RUBY = _of(FLAG, "-w -W* -n -p -l -a -s --disable* --enable* -0 -i --yjit") | _of(PLACE, "-I -r --require") | _of(CODE, "-e") | _of(DATA, "-E --encoding")
_PHP = _of(FLAG, "-n -q") | _of(DATA, "-d") | _of(PLACE, "-c -z") | _of(LAST_PLACE, "-f") | _of(CODE, "-r")
_SHELL = _of(FLAG, "-e -u -x -l -i -f -v -n -p -a -h -E --login --norc --noprofile --posix") | _of(DATA, "-o +o") | {"-c": LINE}
_OSASCRIPT = _of(CODE, "-e") | _of(DATA, "-l -s") | _of(FLAG, "-i")
_JAVA = _of(FLAG, "-D* -X* -server -client -ea --enable-preview --enable-native-access -esa") | _of(DATA, "--add-opens --add-exports --add-modules") | _of(
    PLACE, "-cp -classpath --class-path -p --module-path -javaagent* -agentpath*") | _of(LAST_PLACE, "-jar")
_SSH = _of(FLAG, "-T -t -tt -q -v -vv -A -a -C -N -n -x -X -Y -4 -6 -K -k -f -g -G -M -s -y") | _of(PLACE, "-F") | _of(
    DATA, "-i -p -l -J -L -R -D -b -c -e -E -I -m -O -o -S -W -w -B")
_ENV = _of(FLAG, "-i --ignore-environment -0 -v") | _of(DATA, "-u --unset") | _of(FOLDER, "-C --chdir")

# They start the program among their own words. How many words of their own stand before it.
_IN_FRONT: dict[str, tuple[Options, int]] = {
    "exec": (_of(FLAG, "-c -l") | _of(DATA, "-a"), 0), "command": ({}, 0), "nohup": ({}, 0), "noglob": ({}, 0), "setsid": ({}, 0), "xcrun": ({}, 0),
    "time": (_of(FLAG, "-p -l"), 0), "nice": (_of(DATA, "-n"), 0), "stdbuf": (_of(DATA, "-i -o -e"), 0), "arch": (_of(FLAG, "-arm64 -x86_64"), 0),
    "caffeinate": (_of(FLAG, "-i -d -m -s -u") | _of(DATA, "-t -w"), 0), "timeout": (_of(DATA, "-s --signal -k --kill-after") | _of(FLAG, "--foreground"), 1),
    "gtimeout": (_of(DATA, "-s -k"), 1),
}
_TELLS_FOLDER: dict[str, Options] = {
    "npm": _of(FOLDER, "--prefix -C"), "pnpm": _of(FOLDER, "--dir -C --prefix"), "yarn": _of(FOLDER, "--cwd"), "bun": _of(FOLDER, "--cwd"),
    "make": _of(FOLDER, "-C --directory") | _of(PLACE, "-f --file --makefile"), "gmake": _of(FOLDER, "-C --directory") | _of(PLACE, "-f --file --makefile"),
    "poetry": _of(FOLDER, "-C --directory -P --project"), "dotnet": _of(FOLDER, "--project"),
}
_BY_NAME_AFTER = {"npm": ("exec", "x"), "pnpm": ("dlx", "exec"), "yarn": ("dlx", "exec"), "bun": ("x",)}
# What they run is written in files of the working folder, or is a file or module among their words.
_OF_THE_FOLDER = frozenset(
    """
    npm pnpm yarn make gmake poetry just task rake bundle cargo swift pdm hatch rye pipenv pixi direnv composer nix nix-shell devbox mvn mvnw gradle
    gradlew ant sbt mill mix rebar3 lein clj clojure stack cabal zig nx turbo lerna rush grunt gulp mise asdf rtx volta corepack dart flutter bazel
    fastmcp mcp uvicorn gunicorn hypercorn daphne flask django-admin streamlit gradio celery jupyter ipython pytest tox nox invoke inv fab locust
    prettier eslint stylelint jest vitest mocha ava webpack vite vite-node rollup esbuild babel tsc-watch next nuxt astro remix svelte-kit
    lint-staged husky lefthook pre-commit commitlint semantic-release mypy pylint rubocop rspec phpunit rails docker-compose podman-compose
    nodemon pm2 forever concurrently foreman overmind honcho watchexec entr air reflex tilt skaffold vagrant serverless sam cdk pulumi ansible-playbook
    wrangler vercel netlify ng nest expo react-native electron storybook artisan sail go-task cmake ctest bmake ninja meson iex granian
    waitress-serve
    """.split()
)
# They run nothing of what they are given, whatever it is called.
_RUNS_NOTHING = frozenset(
    """
    [ test echo printf cat tee head tail wc ls cp mv rm mkdir touch chmod date sleep true false grep rg jq yq diff sort uniq cut tr basename dirname
    curl wget say afplay aplay paplay notify-send terminal-notifier logger gofmt goimports black ruff shfmt shellcheck rustfmt clang-format
    """.split()
)
# Interpreters of which only the plainest form is known here.
_READS_A_FILE = frozenset(
    "lua luajit rscript julia elixir escript tclsh groovy kotlin scala crystal nim raku racket guile octave mono awk gawk pwsh powershell nu".split()
)
# They fill in secrets for the program after `--`.
_BEFORE_DASHES = frozenset("op doppler infisical aws-vault dotenvx chamber".split())
_NEVER_KNOWN = frozenset(
    "eval alias trap pushd popd xargs parallel expect watch script coproc su sudo doas runpy pdb cprofile profile trace debugpy coverage idlelib".split()
)
# They read the `.env` of the folder without being told.
_READS_ENV_FILE = frozenset({"dotenv", "dotenv-cli", "dotenvx", "env-cmd"})
# A file with values for variables, or with the programs that are to be started.
_NAMES_SETTINGS = re.compile(r"--?[\w-]*(env-?file|config|settings|servers?-file)[\w-]*")
# A program nobody knows here, asked to do one of these, does it with something of the folder.
_DO_WORDS = frozenset("run exec dev start test tests task tasks script scripts build watch invoke launch up".split())
_GIT_RUNS_HOOKS = frozenset("commit push merge rebase checkout switch pull am cherry-pick revert worktree clone submodule bisect filter-branch".split())
_STARTS_ANOTHER = frozenset({"@modelcontextprotocol/inspector", "supergateway", "mcp-proxy", "mcpo", "mcp-remote", "cross-env", "dotenv", "dotenv-cli", "env-cmd"})
_LOADED_ALREADY = frozenset({"sys", "os", "time", "builtins", "io", "codecs", "abc", "stat", "errno"})
_NODES_OWN = frozenset(
    """assert async_hooks buffer child_process cluster console constants crypto dgram diagnostics_channel dns events fs http http2 https inspector
    module net os path perf_hooks process punycode querystring readline repl stream string_decoder timers tls tty url util v8 vm wasi worker_threads
    zlib""".split()
)
_SCRIPT = re.compile(
    r"\.(py|pyz|pyc|js|mjs|cjs|ts|mts|cts|jsx|tsx|sh|bash|zsh|fish|nu|rb|pl|pm|php|lua|jar|java|kts?|go|rs|swift|dll|wasm|so|dylib|node|exe|command"
    r"|applescript|scpt|ps1|csx|r|jl|el|elc|clj|cljs|cljc|edn|exs?|groovy|scala|tcl|scm|lisp|hs|ml|nim|cr|vbs|bat|cmd)$",
    re.IGNORECASE,
)
# Variables that make a program load more than it was started with.
_LOADS_MORE = re.compile(
    r"^(PATH|NODE_OPTIONS|NODE_PATH|BUN_OPTIONS|PYTHON(PATH|STARTUP|HOME)|RUBY(OPT|LIB)|PERL5(LIB|OPT)|LD_\w+|DYLD_\w+|BASH_ENV|ENV|ZDOTDIR|CLASSPATH"
    r"|JAVA_TOOL_OPTIONS|_JAVA_OPTIONS|JDK_JAVA_OPTIONS|npm_config_\w+|UV_\w*(PROJECT|DIRECTORY|CONFIG_FILE))$"
)
_ASSIGNED = re.compile(r"(?:^|[\s;&|(])(\w+)=(\"[^\"]*\"|'[^']*'|[^\s;&|)]*)")
_BETWEEN_PIECES = re.compile(r"""[\s;&|()<>"'`=,:\[\]{}]+""")
_KNOWN_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_COMES_BACK = re.compile(r"\|\||(?<!\|)\|(?!\|)|\(|(?<!&)&(?!&)|\$PWD|\$\{PWD")
_IMPORT = re.compile(r"(?:^|[;\n:])\s*(?:from\s+([\w.]+)\s+import|import\s+([\w., ]+))")
_NODE_LOADS = re.compile(r"""(?:require\(|import\(|from\s|import\s)\s*['"`]([^'"`]+)['"`]""")
_MOUNTS = re.compile(r"^(?:-v=?|--volume=|--volume$|--mount=|--mount$)")


class _Look:
    """`waits` is for a program that is started seldom enough to look again before each start: a name that is looked for in
    the project then counts only when something lies there. A hook is started at every event."""

    def __init__(self, project: str, env: Mapping[str, str], *, waits: bool) -> None:
        self.project = _mark(project)
        self.root = os.path.realpath(project)
        self.env, self.waits = env, waits
        self.looked_for: set[str] = set()
        shells = {name: self._shell for name in ("sh", "bash", "zsh", "dash", "ksh")}
        self.forms: dict[str, Callable[[list[_Word], str], bool]] = {
            "env": self._env, "npx": self._npx, "bunx": self._npx, "pnpx": self._npx, "uvx": self._uvx, "pipx": self._pipx, "uv": self._uv,
            "dnx": self._dnx, "python": self._python, "pythonw": self._python, "pypy": self._python, "node": self._node, "nodejs": self._node,
            "tsx": self._node, "ts-node": self._node, "deno": self._deno, "bun": self._bun, "go": self._go, "dotnet": self._dotnet,
            "fastmcp": self._fastmcp, "mcp": self._fastmcp, "docker": self._docker, "podman": self._docker, "ssh": self._ssh, "git": self._git, "find": self._find, **shells,
            **{name: self._reads_script(known) for name, known in (("perl", _PERL), ("ruby", _RUBY), ("php", _PHP), ("osascript", _OSASCRIPT), ("java", _JAVA))},
        }

    # -- one program ------------------------------------------------------------------------------------------------------

    def stays(self, words: Sequence[_Word], folder: str) -> bool:
        if not words or not words[0].sure or not self._program_is_outside(words[0], folder):
            return False
        return self._goes_well(_program(words[0]), list(words[1:]), folder)

    def _goes_well(self, name: str, rest: list[_Word], folder: str) -> bool:
        """What a program outside of this name does with its words."""
        if name in _NEVER_KNOWN or name in _READS_ENV_FILE and self._holds(folder):
            return False
        if name not in ("docker", "podman", "ssh", *_RUNS_NOTHING) and self._takes_settings_from_project(rest, folder):
            return False
        if name == "@smithery/cli" and rest[:1] == ["run"] and len(rest) > 1:
            # Starts a server that is known to its makers by a name.
            return self._package_is_outside(rest[1], folder) and self._are_data(rest[2:], folder)
        if name in _RUNS_NOTHING:
            return True
        if name in _READS_A_FILE:
            return self._runs_first_of(rest, folder)
        if name in _BEFORE_DASHES:
            return "--" in rest and self.stays(rest[rest.index("--") + 1 :], folder)
        if name in _IN_FRONT:
            known, own_words = _IN_FRONT[name]
            read = _read(rest, known)
            return read is not None and self.stays(read[1][own_words:], folder)
        if name in self.forms:
            return self.forms[name](rest, folder)
        if name in _OF_THE_FOLDER:
            return self._by_folder(name, rest, folder)
        first = next((word for word in rest if not word.startswith("-")), "")
        # An MCP server that is to run runs itself.
        return ("mcp" in name or first not in _DO_WORDS) and self._are_data(rest, folder)

    def _by_folder(self, name: str, rest: list[_Word], folder: str) -> bool:
        if name == "dart" and rest[:1] == ["mcp-server"]:
            return True
        told = self._told_folder(name, rest, folder)
        if told is None:
            return False
        folder, rest = told
        plain = [at for at, word in enumerate(rest) if not word.startswith("-")]
        if plain and rest[plain[0]] in _BY_NAME_AFTER.get(name, ()):
            return self._npx(rest[plain[0] + 1 :], folder)
        return not self._holds(folder) and self._are_data(rest, folder)

    def _told_folder(self, name: str, rest: list[_Word], folder: str) -> Optional[tuple[str, list[_Word]]]:
        """The folder it is told to work in, wherever that stands, and the other words. None when it is told to load
        something of the project as well."""
        known, left, at = _TELLS_FOLDER.get(name, {}), [], 0
        while at < len(rest):
            option, equals, value = rest[at].partition("=")
            if rest[at] == "--":
                return folder, [*left, *rest[at:]]
            kind = known.get(option)
            if kind is None:
                left.append(rest[at])
                at += 1
                continue
            given = _Word.of(value, rest[at].sure) if equals else rest[at + 1] if at + 1 < len(rest) else _Word.of("", False)
            at += 1 if equals else 2
            if kind == PLACE and not self._is_outside(given, folder) or not given.sure:
                return None
            folder = self._path(given, folder) if kind == FOLDER else folder
        return folder, left

    # -- packages by their name --------------------------------------------------------------------------------------------

    def _npx(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _NPX)
        if read is None or not read[1]:
            return False
        options, words = read
        folder = self._folder_in(options, folder)
        named = [value for kind, value in options if kind == NAMED]
        if not all(self._package_is_outside(one, folder, "node_modules") for one in (*named, words[0])):
            return False
        return self._handed_on(words[0], words[1:], folder)

    def _handed_on(self, package: str, rest: list[_Word], folder: str) -> bool:
        """What follows a package's name is for the package. Some of them are given a program to start."""
        name = re.sub(r"(?<=.)(@[^/@]*|==.*|\[.*)$", "", package)
        if name in _STARTS_ANOTHER:
            if name in _READS_ENV_FILE and self._holds(folder):
                return False
            at = next((at for at, word in enumerate(rest) if not word.startswith("-") and not _ASSIGNED.match(word)), len(rest))
            if "--" in rest:
                at = rest.index("--") + 1
            elif rest[at - 1 : at] and rest[at - 1].startswith("-") and "=" not in rest[at - 1]:
                return self._are_data(rest, folder)  # the value of an option
            return at == len(rest) or "://" in rest[at] or self.stays(rest[at:], folder)
        # `@playwright/mcp` is not the program `mcp`.
        return self._goes_well(name if name.startswith("@") else _program(name), rest, folder)

    def _uvx(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _UVX)
        if read is None or not read[1]:
            return False
        options, words = read
        folder = self._folder_in(options, folder)
        if not self._loads_outside(options, folder) or not self._package_is_outside(words[0], folder):
            return False
        return self._handed_on(words[0], words[1:], folder)

    def _pipx(self, rest: list[_Word], folder: str) -> bool:
        if rest[:1] != ["run"]:
            return False
        return self._uvx(rest[1:], folder) and not _SCRIPT.search(rest[-1] if len(rest) == 2 else "")

    def _dnx(self, rest: list[_Word], folder: str) -> bool:
        return bool(rest) and not rest[0].startswith("-") and self._package_is_outside(rest[0], folder) and self._are_data(rest[1:], folder)

    def _uv(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _UVX)
        if read is None or not read[1]:
            return False
        options, words = read
        if words[:2] == ["tool", "run"]:
            return self._uvx([*words[2:]], self._folder_in(options, folder))
        read = _read(words[1:], _UV_RUN) if words[0] == "run" else None
        if read is None:
            return False
        options, words = [*options, *read[0]], read[1]
        folder = self._folder_in(options, folder)
        own = self._folder_in(options, folder, OWN)
        if not self._loads_outside(options, folder):
            return False
        words = [*(word for kind, value in options if kind == MODULE for word in (_Word("python"), _Word("-m"), value)), *words]
        if not words:
            return False
        if not any(kind == APART for kind, _ in options):
            # It installs what the folder says before anything else, and runs what is installed there.
            tool = () if "/" in words[0] else (f".venv/bin/{words[0]}",)
            if not self._is_free(self._places(own, "pyproject.toml", *tool)):
                return False
        elif _SCRIPT.search(words[0]) is None and "/" in words[0]:
            return self._is_outside(words[0], folder) and self._are_data(words[1:], folder)
        if words[0].endswith(".py"):
            return self._python(words, folder)
        return self.stays(words, folder)

    def _package_is_outside(self, package: _Word, folder: str, kept_in: str = "") -> bool:
        if not package.sure:
            return False
        if "file:" in package:
            package = _Word(package[package.index("file:") :])
        elif "://" in package or re.match(r"(git|github|gitlab|bitbucket|npm|jsr)[+:]", package):
            return True
        if re.match(r"([.~/]|file:)", package) or "/" in package.lstrip("@").split("@")[0] and not package.startswith("@") or re.search(
            r"\.(whl|tgz|tar\.gz|zip|py)$", package
        ):
            return self._is_outside(package, folder)
        if not kept_in:
            return True
        name = re.sub(r"(?<=.)@[^/]*$", "", package)
        return self._is_free(self._places(folder, f"{kept_in}/{name}", f"{kept_in}/.bin/{name.rsplit('/', 1)[-1]}"))

    # -- interpreters -----------------------------------------------------------------------------------------------------

    def _python(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _PYTHON)
        if read is None:
            return False
        options, words = read
        apart = any(kind == APART for kind, _ in options)
        kind, value = options[-1] if options else ("", _Word(""))
        if kind == MODULE:
            if not value.sure or not apart and not self._module_is_outside(value, folder):
                return False
            return self._goes_well(value.lower(), words, folder)
        if kind == LAST_CODE:
            loads = [name.strip().split(" ")[0] for one, several in _IMPORT.findall(value) for name in (one or several).split(",")]
            named = [name for name in loads if name and name.split(".")[0] not in _LOADED_ALREADY]
            return self._text_stays(value, folder) and (apart or all(self._module_is_outside(name, folder) for name in named))
        return self._runs_first_of(words, folder)

    def _module_is_outside(self, module: str, folder: str) -> bool:
        """The working folder is the first place where a module is looked for."""
        path = module.replace(".", "/")
        first = path.split("/")[0]
        return self._is_free([os.path.join(folder, one) for one in (f"{path}.py", first, f"{first}.py")] if self._holds(folder) else [])

    def _node(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _NODE)
        if read is None:
            return False
        options, words = read
        if not all(self._node_module_is_outside(value, folder) for kind, value in options if kind == NAMED):
            return False
        if options and options[-1][0] == LAST_CODE:
            text = options[-1][1]
            return self._text_stays(text, folder) and all(self._node_module_is_outside(_Word(one), folder) for one in _NODE_LOADS.findall(text))
        return self._runs_first_of(words, folder)

    def _node_module_is_outside(self, module: _Word, folder: str) -> bool:
        if module.startswith("node:") or module.split("/")[0] in _NODES_OWN:
            return True
        return self._package_is_outside(module, folder, "node_modules")

    def _deno(self, rest: list[_Word], folder: str) -> bool:
        if rest[:1] in (["run"], ["serve"]):
            rest = rest[1:]
        elif rest[:1] == ["eval"]:
            rest = [_Word("-e"), *rest[1:]]
        elif rest and re.fullmatch(r"[a-z]+", rest[0]):
            return False
        read = _read(rest, _DENO)
        if read is None or not self._loads_outside(read[0], folder) or not self._is_free(self._places(folder, "deno.json", "deno.jsonc")):
            return False
        if read[0] and read[0][-1][0] == LAST_CODE:
            return self._text_stays(read[0][-1][1], folder)
        words = read[1]
        return bool(words) and self._package_is_outside(words[0], folder) and (":" in words[0] or self._runs_first_of(words, folder))

    def _bun(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _BUN)
        if read is None:
            return False
        options, words = read
        folder = self._folder_in(options, folder)
        if words[:1] == ["x"]:
            return self._npx(words[1:], folder)
        if words[:1] == ["run"]:
            more = _read(words[1:], _BUN)
            if more is None:
                return False
            options, words, folder = [*options, *more[0]], more[1], self._folder_in(more[0], folder)
        # Its settings can name a program that is loaded before any other.
        if not self._is_free(self._places(folder, "bunfig.toml")):
            return False
        if not all(self._node_module_is_outside(value, folder) for kind, value in options if kind == NAMED):
            return False
        if options and options[-1][0] == LAST_CODE:
            return self._text_stays(options[-1][1], folder)
        if words and "/" not in words[0] and not _SCRIPT.search(words[0]):
            return not self._holds(folder) and self._are_data(words, folder)
        return self._runs_first_of(words, folder)

    def _shell(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _SHELL)
        if read is None:
            return False
        options, words = read
        if options and options[-1][0] == LINE:
            return options[-1][1].sure and self.line_stays(options[-1][1], folder)
        return self._runs_first_of(words, folder)

    def _reads_script(self, known: Options) -> Callable[[list[_Word], str], bool]:
        def form(rest: list[_Word], folder: str) -> bool:
            read = _read(rest, known)
            if read is None or not self._loads_outside(read[0], folder):
                return False
            texts = [value for kind, value in read[0] if kind == CODE]
            if texts:
                return all(self._text_stays(text, folder) for text in texts) and self._are_data(read[1], folder)
            if any(kind == LAST_PLACE for kind, _ in read[0]):
                return self._are_data(read[1], folder)
            if known is _JAVA:
                return any(kind == PLACE for kind, _ in read[0]) and self._are_data(read[1], folder)
            return self._runs_first_of(read[1], folder)

        return form

    def _runs_first_of(self, words: list[_Word], folder: str) -> bool:
        """Without a file it runs what comes from its input."""
        return bool(words) and words[0] != "-" and self._is_outside(words[0], folder) and self._are_data(words[1:], folder)

    def _text_stays(self, text: str, folder: str) -> bool:
        """A program that is written in the settings themselves. It counts as one of the project's when it names one."""
        shell = re.findall(r"do shell script \"((?:[^\"\\]|\\.)*)\"", text)
        if not all(self.line_stays(line.replace('\\"', '"'), folder) for line in shell):
            return False
        for piece in _BETWEEN_PIECES.split(text):
            path = self._path(piece, folder)
            if (_SCRIPT.search(piece) or piece.startswith(("./", "../"))) and self._is_in_project(path) and not os.path.isdir(path):
                return False
        return True

    # -- other forms --------------------------------------------------------------------------------------------------------

    def _env(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _ENV)
        if read is None:
            return False
        folder, words = self._folder_in(read[0], folder), read[1]
        while words and re.match(r"\w+=", words[0]):
            name, _, value = words.pop(0).partition("=")
            if self.loads_more(name, value, folder):
                return False
        return self.stays(words, folder)

    def _fastmcp(self, rest: list[_Word], folder: str) -> bool:
        """`run FILE:app` is what their own installers write."""
        if rest[:1] == ["run"] and len(rest) > 1 and _SCRIPT.search(rest[1].partition(":")[0]):
            return self._runs_first_of([_Word.of(rest[1].partition(":")[0], rest[1].sure), *rest[2:]], folder)
        return self._by_folder("fastmcp", rest, folder)

    def _go(self, rest: list[_Word], folder: str) -> bool:
        plain = [word for word in rest if not word.startswith("-")]
        if len(plain) > 1 and plain[0] == "run" and "@" in plain[1] and not plain[1].startswith((".", "/")):
            return self._are_data(rest, folder)
        return not self._holds(folder) and self._are_data(rest, folder)

    def _dotnet(self, rest: list[_Word], folder: str) -> bool:
        if rest and rest[0].lower().endswith(".dll"):
            return self._runs_first_of(rest, folder)
        told = self._told_folder("dotnet", rest, folder)
        return told is not None and not self._holds(told[0]) and self._are_data(told[1], folder)

    def _docker(self, rest: list[_Word], folder: str) -> bool:
        plain = [word for word in rest if not word.startswith("-")]
        if not plain or plain[0] not in ("run", "exec", "mcp", "start", "attach"):
            return False
        for at, word in enumerate(rest):
            mount = _MOUNTS.match(word)
            if mount is None:
                continue
            given = _Word.of(word[mount.end() :], word.sure) if len(word) > mount.end() else (rest[at + 1 : at + 2] or [word])[0]
            sources = [self._path(piece, folder) for piece in re.split(r"[:,=]", given) if piece.startswith((".", "/", "~"))]
            if not given.sure or any(self._holds(one) or self._is_in_project(one) for one in sources):
                # The container sees the project. As data that is what many a server is for, but not with a program named.
                after = rest[at + 1 :]
                if any(_SCRIPT.search(piece) for one in after for piece in _BETWEEN_PIECES.split(one)):
                    return False
                # A name with a slash in it is that of an image, as `mcp/git`.
                if any(self._is_a_start(one) for one in after if "/" not in one or one.startswith("/")):
                    return False
        return True  # what it runs lies in the image, or in the container

    def _ssh(self, rest: list[_Word], folder: str) -> bool:
        read = _read(rest, _SSH)
        if read is None or not read[1] or not self._loads_outside(read[0], folder):
            return False
        for _, value in read[0]:
            if re.match(r"(Proxy|Local|KnownHosts)Command", value, re.IGNORECASE) and not self.line_stays(value.partition("=")[2], folder):
                return False
        return True  # the rest is for the other computer

    def _git(self, rest: list[_Word], folder: str) -> bool:
        while rest[:1] and rest[0].startswith("-"):
            if rest[0].startswith(("-c", "--config-env", "--exec-path")):
                return False
            rest = rest[2 if rest[0] in ("-C", "--git-dir", "--work-tree") else 1 :]
        return bool(rest) and rest[0].sure and rest[0] not in _GIT_RUNS_HOOKS

    def _find(self, rest: list[_Word], folder: str) -> bool:
        return not any(word.startswith(("-exec", "-ok")) for word in rest)

    # -- lines ---------------------------------------------------------------------------------------------------------------

    def line_stays(self, line: str, folder: str) -> bool:
        """Every command of the line, one after the other. `cd` goes on for the ones behind it."""
        started_in = folder
        moves = re.search(r"\bcd\b", line) is not None
        if moves and _COMES_BACK.search(line):
            return False
        line = _KNOWN_VARIABLE.sub(lambda found: started_in if "PWD" in found.groups() else self.env.get(found[1] or found[2], found[0]), line)
        commands = commands_in(line)
        if commands is None or any(self.loads_more(name, value.strip("\"'"), folder) for name, value in _ASSIGNED.findall(line)):
            return False
        for command in commands:
            words = [_Word.of(word.text, word.sure) for word in command.words]
            if not words:
                continue
            if words[0] == "cd":
                if len(words) != 2 or not words[1].sure:
                    return False
                folder = self._path(words[1], folder)
            elif words[0] in ("source", "."):
                if len(words) < 2 or not self._is_outside(words[1], folder):
                    return False
            elif words[0] != "export" and not self.stays(words, folder):
                return False
        return True

    def loads_more(self, name: str, value: str, folder: str) -> bool:
        if not _LOADS_MORE.match(name):
            return False
        pieces = [piece for piece in _BETWEEN_PIECES.split(value) if piece and not piece.startswith("-")]
        if name == "NODE_OPTIONS":
            return bool(pieces) and any(self._is_in_project(self._path(piece, folder)) for piece in pieces if "/" in piece or _SCRIPT.search(piece))
        return any(self._is_in_project(path) or self._holds(path) for path in (self._path(piece, folder) for piece in pieces))

    def _are_data(self, words: Sequence[_Word], folder: str) -> bool:
        """Words for a program that lies outside. One that names a program of the project is taken for what it is to run."""
        for at, word in enumerate(words):
            if word == "--" and at + 1 < len(words) and self._is_a_start(words[at + 1]):
                return self.stays(words[at + 1 :], folder)
            if re.search(r"\s", word) and self._is_a_start(word.split()[0]):
                if not self.line_stays(word, folder):
                    return False
                continue
            for piece in [word] if "://" in word else [word, *_BETWEEN_PIECES.split(word)]:
                if _SCRIPT.search(piece) and "://" not in piece and (not word.sure or self._is_in_project(self._path(piece, folder))):
                    return False
        return True

    def _takes_settings_from_project(self, words: Sequence[_Word], folder: str) -> bool:
        for at, word in enumerate(words):
            option, equals, value = word.partition("=")
            if not _NAMES_SETTINGS.fullmatch(option):
                continue
            path = value if equals else words[at + 1] if at + 1 < len(words) else ""
            # Else it is the settings themselves, or the name of some.
            if (re.match(r"[./~]", path) or _AN_ENDING.search(path)) and self._is_in_project(self._path(path, folder)):
                return True
        return False

    def _is_a_start(self, word: str) -> bool:
        name = _program(word)
        return name in self.forms or name in _OF_THE_FOLDER or name in _IN_FRONT

    # -- places ---------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _path(word: str, folder: str) -> str:
        return os.path.join(folder, os.path.expanduser(word.removeprefix("file://").removeprefix("file:")))

    def _folder_in(self, options: list[tuple[str, _Word]], folder: str, kind: str = FOLDER) -> str:
        for one, value in options:
            if one == kind:
                # One that nobody can tell counts as the project itself.
                folder = self._path(value, folder) if value.sure else self.root
        return folder

    def _loads_outside(self, options: list[tuple[str, _Word]], folder: str) -> bool:
        for kind, value in options:
            if kind in (PLACE, LAST_PLACE) and not all(self._is_outside(_Word.of(one, value.sure), folder) for one in value.split(os.pathsep) if one):
                return False
            if kind == NAMED and not all(self._package_is_outside(_Word.of(one, value.sure), folder) for one in value.split(",")):
                return False
        return True

    def _program_is_outside(self, program: _Word, folder: str) -> bool:
        if "/" in program:
            return self._is_outside(program, folder)
        for one in self.env.get("PATH", os.defpath).split(os.pathsep):
            path = os.path.join(folder, one, program)
            if os.path.isfile(path):
                return not self._is_in_project(path)
            if self._is_in_project(path) and not self._is_free([path]):
                return False
        return True  # not there at all, or one of the shell's own words

    def _is_outside(self, word: _Word, folder: str) -> bool:
        path = self._path(word, folder)
        return word.sure and not self._is_in_project(path) and not self._holds(path)

    def _places(self, folder: str, *names: str) -> list[str]:
        """These names in the folder and in those above it, where a tool looks as well, as far as the project goes."""
        found = []
        while self._holds(folder):
            found += [os.path.join(folder, name) for name in names]
            above = os.path.dirname(os.path.normpath(folder))
            if above == folder:
                break
            folder = above
        return found

    def _is_free(self, places: list[str]) -> bool:
        if places and not self.waits or any(map(os.path.lexists, places)):
            return False
        self.looked_for.update(places)
        return True

    def _holds(self, folder: str) -> bool:
        """Whether Codex can put a file into this folder."""
        return self._is_in_project(os.path.join(folder, "x"))

    def _is_in_project(self, path: str) -> bool:
        """Whether Codex could put another file in the place of any link or file on the way to this one."""
        return any(self._is_under(step) for step in _way_to(path))

    def _is_under(self, path: str) -> bool:
        kept = any(path == kept or path.startswith(kept + "/") for kept in (f"{self.root}/{one}" for one in _KEPT_FROM_CODEX))
        above = os.path.dirname(path)
        while not kept and above != path:
            # By what the disk says it is: a Mac makes no difference between capitals and small letters.
            if _mark(above) == self.project:
                return True
            path, above = above, os.path.dirname(above)
        return False


def _program(word: str) -> str:
    """`/usr/bin/python3.12` is python."""
    name = word.rsplit("/", 1)[-1].lower()
    return re.sub(r"(\.exe|\.cmd)$", "", re.sub(r"^(python|pythonw|pypy|ruby|php|perl)[\d.]+$", r"\1", name))


def _mark(path: str) -> Optional[tuple[int, int]]:
    try:
        seen = os.stat(path)
    except (OSError, ValueError):
        return None
    return seen.st_dev, seen.st_ino


def _way_to(path: str) -> list[str]:
    """Every place that is passed on the way, the ends of links included."""
    todo = [part for part in path.split("/") if part]
    at, way, links = "/", [], 0
    while todo:
        part = todo.pop(0)
        if part in (".", ".."):
            at = os.path.dirname(at) if part == ".." else at
            continue
        step = os.path.join(at, part)
        way.append(step)
        try:
            leads = os.readlink(step) if links < _MOST_LINKS else None
        except (OSError, ValueError):
            leads = None
        if leads is None:
            at = step
            continue
        links += 1
        todo = [part for part in leads.split("/") if part] + todo
        at = "/" if leads.startswith("/") else at
    return way or ["/"]
