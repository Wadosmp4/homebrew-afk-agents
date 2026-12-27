"""Which hooks and MCP servers stay, and which are left out because they may run a program from the project. Nothing here is
started: it is about what is recognised.

The tables have entries as people have them: from the README files of MCP servers, and the usual hooks for notifications and
formatting. `P` is the project, in which Codex starts all of them, and `O` a folder outside. Beside each is why."""
from __future__ import annotations

import os

import pytest

from companion.adapters.codex_own_programs import changes_go_unasked, find

ON_THE_PATH = """npx npm pnpm yarn bun bunx deno node tsx python python3 uv uvx pipx docker podman ssh sh bash env make go cargo dotnet dnx java
ruby perl php osascript git jq curl terminal-notifier notify-send say afplay prettier eslint gofmt black nx mise mix dart sbt fastmcp
mcp uvicorn github-mcp-server mcp-server-git docker-compose xcrun tee cat poetry timeout nohup direnv make gh""".split()


@pytest.fixture
def places(tmp_path, monkeypatch):
    project, outside, bin_ = tmp_path / "project", tmp_path / "outside", tmp_path / "bin"
    for folder in (
        project / "src", project / "dist", project / "tools", project / "node_modules" / ".bin", project / "node_modules" / "@me" / "tool",
        project / ".codex" / "hooks", project / ".git", project / "kit", project / ".venv" / "bin", outside / "dist", bin_, tmp_path / "home",
    ):
        folder.mkdir(parents=True)
    files = (
        ".env", "servers.json", "server.py", "helper.py", "run", "src/index.js", "dist/index.js", "tools/server.py", "kit/pyproject.toml", "kit/package.json",
        "node_modules/.bin/local", ".codex/hooks/own.py", ".venv/bin/python", "data.db", "Makefile", "package.json",
    )
    for file in files:
        (project / file).write_text("x")
    for file in ("server.py", "weather.py", "index.js", "dist/index.js", "x.jar"):
        (outside / file).write_text("x")
    for name in ON_THE_PATH:
        (bin_ / name).write_text("x")
    (project / ".codex" / "hooks" / "leads_out.py").symlink_to(project / "src" / "index.js")
    (outside / "leads_in.py").symlink_to(project / "server.py")
    (outside / "leads_in").symlink_to(project)
    (project / "leads_out.py").symlink_to(outside / "server.py")
    (bin_ / "linked-server").symlink_to(project / "run")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(bin_))
    return {"P": str(project), "O": str(outside)}


def _filled(places, text):
    return text.replace("{P}", places["P"]).replace("{O}", places["O"]) if isinstance(text, str) else text


def _server(places, line, *, env=None, cwd=None, start_in=None):
    words = [_filled(places, word) for word in line]
    server = {"command": words[0], "args": words[1:], "env": {name: _filled(places, value) for name, value in (env or {}).items()}}
    return find(places["P"], {"x": {**server, **({"cwd": _filled(places, cwd)} if cwd else {})}}, [], [], start_in=start_in)


# One line each: the words, and why. A word with blanks is in brackets.
def _table(text: str) -> list:
    rows = []
    for row in text.strip().splitlines():
        line, _, why = row.partition(" # ")
        words, word = [], None
        for piece in line.split():
            if word is None and piece.startswith("⟨"):
                word = []
            if word is None:
                words.append(piece)
                continue
            word.append(piece)
            if piece.endswith("⟩"):
                words.append(" ".join(word)[1:-1])
                word = None
        assert why and word is None, row
        rows.append(pytest.param(words, id=f"{line.strip()} ({why.strip()})"))
    return rows


SERVERS_THAT_STAY = _table(
    """
npx -y @modelcontextprotocol/server-filesystem {P} # a package by its name; the folder is what it is for
npx -y @modelcontextprotocol/server-filesystem . # the same with the short word for it
npx -y @modelcontextprotocol/server-memory # a package by its name
npx -y @upstash/context7-mcp@latest --api-key abc # a version and a key
npx @playwright/mcp@latest --headless # no -y
npx -y mcp-remote https://mcp.linear.app/sse # an address
npx --yes --package=@scope/pkg mcp-bin --port 3000 # the package named apart
npx -y @sentry/mcp-server@latest --access-token=x # an option with a value
npx -y chrome-devtools-mcp@latest --browser-url=http://127.0.0.1:9222 # an address in an option
npx -y @supabase/mcp-server-supabase@latest --read-only --project-ref=abc # flags
bunx -y some-server # bun's npx
bun x some-server stdio # the same in two words
pnpm dlx some-server # pnpm's npx
yarn dlx some-server --stdio # yarn's npx
npm exec -y -- some-server --stdio # npm's long form
uvx mcp-server-git --repository {P} # a package by its name; the folder is data
uvx mcp-server-sqlite --db-path ./data.db # a file with data
uvx --from git+https://github.com/oraios/serena serena start-mcp-server --project {P} # from an address
uvx --python 3.12 --with httpx mcp-server-fetch@latest # options of uvx itself
uv tool run mcp-server-time --local-timezone=Europe/Berlin # the long form of uvx
pipx run mcp-server-fetch # a package by its name
uv --directory {O} run weather.py # the usual form for Python servers
uv run --directory {O} server.py # the folder on the other side
uv --project {O} --directory {O} run some-tool # both
uv run --script {O}/server.py # a script that brings its own needs
uv run --no-project --with mcp python {O}/server.py # an interpreter behind it
python3 {O}/server.py --root {P} # a file outside; what follows is data
{O}/server.py # a program by its whole path
python -m mcp_server_fetch # a module that does not lie in the project
/usr/bin/env python3 {O}/server.py # env in front
env API_KEY=x LOG=debug npx -y some-server # env with values
node {O}/dist/index.js --config {O}/config.json --db {P}/data.db # a file outside, with its own settings, and data
npx -y some-server --config ⟨{"a": "./x.json"}⟩ # settings in the line itself
npx -y @smithery/cli@latest run @owner/server --key x # starts a server by its name
npx -y @smithery/cli@latest run @owner/server --config ⟨{}⟩ # the same with settings
node --no-warnings --max-old-space-size=4096 {O}/index.js # options of node itself
node --env-file={O}/.env {O}/index.js # a file with values
deno run -A --allow-read=. npm:@some/mcp # a package by its address
deno run -N -R=node_modules -W=node_modules --node-modules-dir=auto jsr:@pydantic/mcp-run-python stdio # the same from another place
bun run {O}/index.js # a file outside
bun {O}/index.js # the same without run
npm --prefix {O} start # told to work outside
pnpm --dir {O} run mcp # the same for pnpm
yarn --cwd {O} mcp # the same for yarn
make -C {O} mcp # the same for make
ruby {O}/server.rb # a file outside
java -jar {O}/x.jar stdio # a jar outside
docker run -i --rm -e GITHUB_PERSONAL_ACCESS_TOKEN ghcr.io/github/github-mcp-server # runs in a container
docker run -i --rm --mount type=bind,src={P},dst=/projects/p mcp/filesystem /projects # the project is there as data
docker run -i --rm -v {P}:/repo mcp/git # the same by the short option
docker run IMAGE python server.py # a file of the image
docker exec -i box node dist/index.js # a file of the container
docker mcp gateway run # Docker's own servers
ssh host node dist/index.js # on another computer
ssh -i ~/.ssh/key user@host mcp-server --stdio # with a key
github-mcp-server stdio # a program on the PATH
mcp-server-git --repository {P} # the same with the folder as data
sh -c ⟨npx -y some-server --port 3000⟩ # one simple command
bash -c ⟨cd {O} && node index.js⟩ # goes outside first
bash -lc ⟨cd {O} && exec uv run server.py⟩ # the same with a login shell
bash -c ⟨source {O}/venv/activate && python -m mcp_server_fetch⟩ # reads a file outside first
python3 -c ⟨print(1)⟩ # a text of its own
node -e ⟨console.log(require('fs').readdirSync('.').length)⟩ # a text that loads what node brings
dotnet {O}/Server.dll # a file outside
dotnet run --project {O} # told to work outside
dnx Some.Mcp.Server@1.0.0 --yes # NuGet's npx
go run github.com/x/server@latest # a module by its address
dart mcp-server --force-roots-fallback # Dart's own server
xcrun mcpbridge # Apple's own server
poetry --directory {O} run some-server # told to work outside
python3 .codex/hooks/own.py # Codex keeps itself out of this folder
uvx mcp-proxy https://example.com/sse # an address
uvx mcpo --port 8000 -- uvx mcp-server-time # starts another one that stays
timeout 60 npx -y some-server # a program in front
uv run --with fastmcp fastmcp run {O}/server.py # what `fastmcp install` writes
uv run --with mcp[cli] mcp run {O}/server.py:app # what `mcp install` writes
java -Xmx512m -jar {O}/x.jar --stdio # options on both sides
npx -y @anthropic-ai/claude-code mcp serve # a package with words of its own
npx -y mcp-remote@latest https://x.example/mcp --header ⟨Authorization: Bearer x⟩ # an address and a word with blanks
npx -y @modelcontextprotocol/server-postgres postgresql://localhost/db # an address of a database
npx shadcn@latest mcp # a package with a version
uvx --from mcp-alchemy==2025.8 --with psycopg2-binary mcp-alchemy # a version that is held
uvx basic-memory mcp # a package with a word of its own
npx -y @cloudflare/mcp-server-cloudflare run abc # a server by its name, which is to run itself
uvx mcp-server-qdrant --collection-name x # a value of one letter
serena start-mcp-server --context codex --project {P} # a program that is not on the PATH here
op run --env-file={O}/.env -- npx -y some-server # secrets for a program that stays
op run -- npx -y some-server # the same without a file
docker run -i --rm --env-file {P}/.env mcp/x # what runs in a container is not looked at
docker run -i --rm -v {O}:/data image python /data/x.py # a folder outside, seen from a container
npm run mcp --prefix {O} # the folder behind the rest
"""
)

SERVERS_LEFT_OUT = _table(
    """
{P}/run # a program of the project
./run # the same from the working folder
{P}/.venv/bin/python {O}/server.py # an interpreter in the project
linked-server --stdio # a link on the PATH that leads into the project
python3 server.py # a file of the project
python3 {P}/tools/server.py --stdio # the same by its whole path
python3 . # the folder itself
python3 -u -X dev tools/server.py # behind options
python3 {O}/leads_in.py # a link into the project
python3 {O}/leads_in/server.py # a folder that is a link
python3 leads_out.py # a link of the project, which can be changed
python3 not_there_yet.py # not there yet, and named all the same
python -m helper # a module that lies there
python -m tools.server # a folder that lies there
python3 -c ⟨import helper; helper.main()⟩ # loads a file that lies there
python3 -c ⟨exec(open('tools/server.py').read())⟩ # reads a program that lies there
python3 # reads what it runs from who knows where
node . # the folder itself
node {P} # the same by its whole path
node dist/index.js # a file of the project
node dist # a folder of it
node --import=./src/index.js {O}/index.js # loads one before
node -r ./src/index.js {O}/index.js # the same by the short option
node --require @me/tool {O}/index.js # loads a package that lies there
node -e ⟨require('./src/index.js')⟩ # a text that loads one
node --run mcp # a script of the package.json
tsx src/index.ts # a file of the project
npx tsx src/index.ts # the same through npx
npx -y local # a package that lies there
npx @me/tool@1.2 # the same with a scope
npx -y --package=@me/tool x # named apart
npx . # the folder itself
npx -y nx mcp # runs what the folder defines
npx -y @modelcontextprotocol/inspector node . # starts another program
npx -y supergateway --stdio ⟨node dist/index.js⟩ # the same in one word
bunx local # bun's npx
npm exec local # npm's long form
npm --prefix {P}/kit exec local # told to look in the project
npm run mcp # what the package.json says
npm --prefix kit start # in a folder of it
pnpm --dir {P} mcp # by its whole path
yarn mcp # what the package.json says
bun run mcp # the same
bun src/index.ts # a file of the project
deno run -A src/server.ts # a file of the project
deno task mcp # what the deno.json says
make mcp # what the Makefile says
make -C kit mcp # in a folder of it
uvx --from . some-tool # the project as a package
uvx --from {P} some-tool # the same by its whole path
uv tool run --from . some-tool # the long form
uvx --with-editable . some-tool # loaded beside it
uvx --from=./kit some-tool # with an equals sign
uvx fastmcp run server.py # a program that runs a file
pipx run --spec . some-tool # the project as a package
pipx run ./server.py # a file of it
uv run server.py # a file of the project
uv run --an-option-nobody-knows some-tool # an unknown form
npx --an-option-nobody-knows some-server # the same
node --an-option-nobody-knows {O}/index.js # the same
uv --directory kit run some-tool # in a folder of it
uv --directory {P}/kit run some-tool # the same by its whole path
uv run --project {P}/kit --directory {O} some-tool # the needs of the project
uv run --directory {O} python {P}/server.py # outside, and back
uv run --with mcp mcp run server.py # a program that runs a file
fastmcp run tools/server.py:app # a file with a name in it
mcp run server.py # the same
uvicorn tools.server:app # a module with a name in it
python -m uvicorn tools.server:app # the same as a module
sh -c ⟨node .⟩ # in a shell
sh -c ⟨exec python3 server.py⟩ # with exec
bash -c ⟨cd kit && node index.js⟩ # goes into a folder of it
bash -c ⟨cd {P} && npm start⟩ # the same by its whole path
bash -c ⟨(cd {O}); ./run⟩ # comes back from there
bash -c ⟨cd {O} | ./run⟩ # does not go there at all
bash -c ⟨$SERVER --stdio⟩ # nobody can tell
bash server.sh # a file of the project
bash # reads what it runs from who knows where
env NODE_OPTIONS=--require=./src/index.js npx -y some-server # loads one before
env -C {P} ./run # goes there first
docker compose run mcp # what the compose file says
docker-compose up # the older name
docker run -i -v {P}:/app node:22 node /app/dist/index.js # a file of the project, seen from a container
docker run -i --mount type=bind,src={P}/dist,dst=/x node:22 node /x/index.js # the same by the long option
dotnet run --project . # the folder itself
dotnet run # the same without a word
go run . # the folder itself
go run ./cmd/server # a folder of it
cargo run --release # what the Cargo.toml says
dart run # what the folder defines
mix run # the same
sbt run # the same
nx mcp # the same
mise run mcp # the same
poetry run some-server # the same
ruby server.rb # a file of the project
java -cp build/classes Main # classes of the project
direnv exec . some-server # what the .envrc says
timeout 60 node . # a program in front
fastmcp run {O}/server.py server.py # a second file
npx -y tsx watch src/index.ts # a file behind a word
npx -y -c ⟨node .⟩ # a line for a shell
npx -y concurrently ⟨npm start⟩ # the same as a word
npx -y mcp-proxy -- node dist/index.js # starts another program
npx -y file:. # the folder as an address
uvx --from ⟨some-tool @ file://{P}⟩ some-tool # the same for uv
uvx --with-requirements requirements.txt x # what the file says is installed
uvx python server.py # an interpreter from a package
uv run python -m helper # a module that lies there
uv sync # not a form that starts a server
python3 -m fastmcp run server.py # a module that runs a file
python3 -um helper # two options in one word
node -r ts-node/register src/index.ts # a file of the project
node --eval ⟨import('./dist/index.js')⟩ # a text that loads one
bun . # the folder itself
sh -ec ⟨node dist/index.js⟩ # two options in one word
bash -c ⟨source .venv/bin/activate && python -m x⟩ # reads a file of the project first
bash -c ⟨export PYTHONPATH=src; python3 {O}/server.py⟩ # loads from there
bash -c ⟨cd {O}; cd {P}; ./run⟩ # comes back
env -S ⟨node .⟩ # a line in one word
env PATH={P}/bin:/usr/bin some-server # looked for there first
ssh -o ProxyCommand=./proxy.sh host x # starts a program here first
php artisan mcp:start # a file of the project
perl -Ilib server.pl # loads from there as well
npm x tsx server.ts # npm's npx, and a file
op run -- node . # secrets for a program of the project
op run --env-file=.env -- npx -y some-server # values from the project, which can load a program
op run --env-file={P}/.env -- npx -y some-server # the same by its whole path
npx -y some-server --config {P}/config.json # settings from the project
npx -y some-server --config-file=./config.toml # the same with an equals sign
uvx mcp-proxy --named-server-config {P}/servers.json # a list of programs to start
uvx mcpo --config {P}/servers.json # the same
node --env-file=.env {O}/index.js # values from the project
npx -y dotenv-cli -- npx -y some-server # reads the .env of the folder without a word
npx -y @smithery/cli@latest run ./server.js # a file of the project
npx -y @smithery/cli@latest dev # what the folder defines
some-tool Server.java # a file to run, for an unknown program
some-tool -l init.el # the same for an editor
pwsh ./server.ps1 # a file of the project
pwsh server # the same without an ending
nu server.nu # a file of the project
rscript server.R # the same
dotnet-script main.csx # the same
clj -M server.clj # the same
go-task mcp # what the folder defines
cmake --build . # the same
bmake mcp # the same
iex -S mix # the same
granian --interface asgi tools.server:app # a module with a name in it
waitress-serve tools.server:app # the same
python3 -m runpy helper # a module that runs another
python3 -m pdb server.py # the same with a file
some-runner run mcp # an unknown program that is to run something
npx -y some-cli dev # the same from a package
some-launcher --command ⟨node .⟩ # a line in one word, for an unknown program
npx -y some-launcher -- node . # a program behind the dashes
"""
)


@pytest.mark.parametrize("line", SERVERS_THAT_STAY)
def test_a_server_that_stays(places, line):
    assert _server(places, line).names() == {}


@pytest.mark.parametrize("line", SERVERS_LEFT_OUT)
def test_a_server_that_is_left_out(places, line):
    assert _server(places, line).servers == ["x"]


HOOKS_THAT_STAY = _table(
    """
osascript -e 'display notification "Codex is done" with title "Codex"' # a text of its own
osascript -e "display notification \\"$MESSAGE\\"" -e 'beep' # with what the shell fills in
terminal-notifier -title Codex -message "Done" -sound default # a program on the PATH
notify-send "Codex" "Turn finished" # the same on Linux
say "$MESSAGE" # the same
afplay /System/Library/Sounds/Glass.aiff # a sound
curl -s -d "Codex is done" https://ntfy.sh/topic # an address
curl -s -X POST https://hooks.slack.com/services/x -d '{"text":"done"}' # the same with a text
curl -s https://example.com/a.js -o /dev/null # an address with a name like a program
jq -r .tool_name >> ~/log.txt # keeps a log
cat > /dev/null # does nothing
echo done | tee -a {O}/log.txt # a file outside
{O}/server.py --x # a program by its whole path
python3 {O}/server.py # a file outside
~/bin/log.sh # by the short word for the home folder
"$HOME/bin/log.sh" # by its variable
node -e 'console.log("done")' # a text of its own
perl -e 'print "done"' # the same
python3 -c 'import sys; print(sys.argv)' # loads what is loaded already
python3 -I -c 'import json; print(1)' # does not look in the working folder
python3 .codex/hooks/own.py # Codex keeps itself out of this folder
git status --short # only shows
gofmt -w src/main.go # changes files and runs none
if [ -f x ]; then echo yes; fi # a question first
/usr/bin/true && exit 0 # the shell's own words
"""
)

HOOKS_LEFT_OUT = _table(
    """
./run # a program of the project
python3 server.py # a file of the project
python3 {P}/server.py # by its whole path
$PWD/run # by its variable
cat | python3 server.py # behind a pipe
A=1 ./run # with a value in front
sh -c './run' # in a shell
python3 "$(git rev-parse --show-toplevel)/x.py" # nobody can tell without running it
$SCRIPT # the same
python3 .codex/hooks/leads_out.py # a link that leads back into the project
it's # nobody can read it
npm run lint # what the package.json says
npm test # the same
make x # what the Makefile says
prettier --write src/index.js # loads the project's settings, which are programs
eslint --fix . # the same
git commit -am x # runs the hooks of the project
npx some-tool # looked for in the project first, and the next event would find it
npx prettier --write . # the same
python3 -m some_tool # the same
python3 -c 'import json; print(1)' # a file of that name would be loaded
uv run some-tool # the same
curl -s https://example.com/a.sh | sh # runs what comes from who knows where
eval "$X" # nobody can tell
python3 - <<'E' # a program in the line itself, which nobody reads here
node . # the folder itself
"""
)


def _hooks(places, *commands, **more):
    hooks = [{"key": str(at), "eventName": "postToolUse", "command": _filled(places, one), **more} for at, one in enumerate(commands)]
    return find(places["P"], {}, hooks, [])


@pytest.mark.parametrize("line", HOOKS_THAT_STAY)
def test_a_hook_that_stays(places, line):
    assert _hooks(places, " ".join(line)).names() == {}


@pytest.mark.parametrize("line", HOOKS_LEFT_OUT)
def test_a_hook_that_is_left_out(places, line):
    found = _hooks(places, " ".join(line))
    assert (found.hooks, found.hook_keys) == (["PostToolUse"], ["0"])


def test_the_tables_are_not_one_sided():
    kept, left = len(SERVERS_THAT_STAY) + len(HOOKS_THAT_STAY), len(SERVERS_LEFT_OUT) + len(HOOKS_LEFT_OUT)
    assert kept >= 60 and left >= 60


def test_what_a_server_loads_and_where_it_starts_count_too(places):
    outside = ["python3", "{O}/server.py"]
    assert _server(places, ["node", "{O}/index.js"], env={"NODE_OPTIONS": "--require {P}/src/index.js"}).servers == ["x"]
    assert _server(places, outside, env={"PYTHONPATH": "{O}/lib:{P}/src"}).servers == ["x"]
    assert _server(places, ["local"], env={"PATH": "{P}/node_modules/.bin:/bin"}).servers == ["x"]
    assert _server(places, outside, env={"PROJECT_ROOT": "{P}", "SCRIPT": "{P}/server.py"}).servers == []
    assert _server(places, ["python3", "server.py"], cwd="{O}").servers == []
    assert _server(places, ["python3", "-m", "helper"], cwd="{O}").servers == []
    assert _server(places, ["npm", "start"], cwd="{O}").servers == []
    assert _server(places, ["node", "index.js"], cwd="src").servers == ["x"]


def test_one_that_is_off_or_has_an_address_is_no_matter(places):
    servers = {"a": {"url": "https://x/server.py"}, "b": {"command": "./run", "enabled": False}, "c": {"command": "./run"}}
    assert find(places["P"], servers, [], []).servers == ["c"]


@pytest.mark.parametrize("line", [["npx", "tool"], ["python3", "-m", "tool"], ["bun", "{O}/index.js"], ["uv", "run", "{O}/server.py"], ["uv", "run", "some-tool"], ["deno", "run", "npm:x"]], ids=" ".join)
def test_where_a_server_would_look_first_is_known(places, line):
    """It stays, as nothing lies there. Should something appear, it counts."""
    found = _server(places, line)
    assert found.servers == [] and found.looked_for
    path = sorted(found.looked_for)[0]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    assert _server(places, line).servers == ["x"]


def test_a_hook_that_cannot_be_left_out_is_told_apart(places):
    found = _hooks(places, "./run", isManaged=True)
    assert found.fixed_hook == "PostToolUse" and found.hook_keys == []
    assert _hooks(places, "./run", enabled=False).names() == {}


def test_a_hook_of_a_plugin_names_its_own_folder(places, tmp_path):
    plugin = tmp_path / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    more = {"pluginId": "x@y", "sourcePath": str(plugin / "hooks" / "hooks.json")}
    assert _hooks(places, "${CLAUDE_PLUGIN_ROOT}/hooks/x.sh", **more).names() == {}
    assert _hooks(places, "${CLAUDE_PLUGIN_ROOT}/hooks/x.sh").hooks == ["PostToolUse"]


def test_a_plugin_is_named_for_its_server(places):
    found = find(places["P"], {}, [], [("one", {"command": "npx", "args": ["other"]}), ("two", {"command": "npx", "args": ["local"]})])
    assert found.plugins == ["two"]


def test_capitals_make_no_other_file_where_the_disk_makes_none(places):
    louder = places["P"].replace("/project", "/PROJECT")
    if not os.path.exists(louder):
        pytest.skip("this disk tells them apart")
    assert _server(places, ["python3", louder + "/server.py"]).servers == ["x"]


@pytest.mark.parametrize(
    "mode, sandbox, matters",
    [("default", "workspace_write", True), ("default", None, True), ("default", "read_only", False), ("default", "full_access", False), ("auto", "workspace_write", False)],
)
def test_it_matters_where_changes_go_unasked(mode, sandbox, matters):
    assert changes_go_unasked(mode, sandbox) is matters


# -- where a server is started --------------------------------------------------------------------------------------------


@pytest.fixture
def empty(tmp_path):
    (tmp_path / "start").mkdir()
    return str(tmp_path / "start")


ELSEWHERE = _table(
    """
npx -y some-server # looked for in the project first
npx -y @modelcontextprotocol/server-filesystem {P} # the project by its whole path
uvx mcp-server-git --repository {P} # the same
uvx mcp-server-fetch@latest # with a version
python -m mcp_server_fetch # loads whatever has the right name in the folder
python -m mcp.server --port 3000 # a module with a dot
python3 {O}/server.py # a file outside
uvx --with httpx mcp-server-time # with something beside it
node {O}/index.js --port 3000 # a file outside
npx -y mcp-remote https://x.example/mcp # an address
bash -lc ⟨npx -y some-server⟩ # in a shell
github-mcp-server stdio # a program on the PATH
"""
)
WHERE_IT_IS = _table(
    """
npx -y @modelcontextprotocol/server-filesystem . # the folder by its short word
uvx mcp-server-sqlite --db-path ./data.db # a path from here
uvx mcp-server-sqlite --db-path=test.db # the same without the dot
npx -y some-server --root src # a folder of the project by its name
npx -y some-server --out ../reports # a folder beside it
deno run --allow-read=. npm:@some/mcp # in an option
"""
)


@pytest.mark.parametrize("line", ELSEWHERE)
def test_a_server_that_is_started_elsewhere(places, empty, line):
    found = _server(places, line, start_in=empty)
    assert (found.moved, found.servers, found.start_in) == (["x"], [], empty)
    # Nothing that turns up in the project later is on its way any more.
    assert found.looked_for == frozenset()


@pytest.mark.parametrize("line", WHERE_IT_IS)
def test_a_server_that_goes_by_the_folder_it_is_started_in_stays_there(places, empty, line):
    found = _server(places, line, start_in=empty)
    assert (found.moved, found.servers) == ([], [])


def test_only_a_server_that_would_stay_is_started_elsewhere(places, empty, tmp_path):
    for line in (["npx", "local"], ["python3", "server.py"], ["npm", "start"]):
        assert (_server(places, line, start_in=empty).moved, _server(places, line, start_in=empty).servers) == ([], ["x"])
    line = ["npx", "-y", "some-server"]
    assert _server(places, line, start_in=empty, cwd="{O}").moved == []
    assert _server(places, line, start_in=empty, env={"DATA": "./data"}).moved == []
    assert _server(places, line).moved == []
    # A folder that Codex can write to is no help.
    inside = os.path.join(places["P"], "start")
    os.mkdir(inside)
    assert _server(places, line, start_in=inside).moved == []


def test_a_plugins_server_cannot_be_started_elsewhere(places, empty):
    """Codex takes no settings for it."""
    found = find(places["P"], {}, [], [("one", {"command": "npx", "args": ["other"]})], start_in=empty)
    assert found.moved == [] and found.looked_for
