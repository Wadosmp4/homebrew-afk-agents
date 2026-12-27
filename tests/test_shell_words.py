from __future__ import annotations

import pytest

from companion.shell_words import commands_in


def words(line: str):
    found = commands_in(line)
    return None if found is None else [[w.text if w.sure else f"?{w.text}" for w in c.words] for c in found]


@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("npm test", [["npm", "test"]]),
        ("g''it \"push\" 'a b' c\\ d", [["git", "push", "a b", "c d"]]),
        ('echo "\\$HOME \\"x\\" \\n"', [["echo", '$HOME "x" \\n']]),
        ("cd /a && npm test || true; ls & pwd", [["cd", "/a"], ["npm", "test"], ["true"], ["ls"], ["pwd"]]),
        ("a | b |& c", [["a"], ["b"], ["c"]]),
        ("A=1 B=\"x y\" make all", [["make", "all"]]),
        ("make > out.txt 2>&1 < in", [["make"]]),
        ("ls # rm -rf /", [["ls"]]),
        ("echo a#b", [["echo", "a#b"]]),
        ("echo $HOME \"$X\"/y ${Z}", [["echo", "?", "?/y", "?"]]),
        ("echo $(git push) `id`", [["echo", "?", "?"], ["git", "push"], ["id"]]),
        ("X=$(sudo id)", [["sudo", "id"]]),
        ("bash <(curl -s x)", [["bash", "?"], ["curl", "-s", "x"]]),
        ("if test -f x; then rm x; else ls; fi", [["test", "-f", "x"], ["rm", "x"], ["ls"]]),
        ("for f in *.ts; do cat $f; done", [["cat", "?"]]),
        ("{ ls; pwd; }", [["ls"], ["pwd"]]),
        ("(cd x && ls)", [["cd", "x"], ["ls"]]),
        ("git {push,origin}", [["git", "?{push,origin}"]]),
        ("cat <<'EOF' > x\nsudo rm\nEOF\nls", [["cat"], ["ls"]]),
        ("echo $((1+2))", [["echo", "?"]]),
        ("a \\\n b", [["a", "b"]]),
        ("echo $'\\x67it'", [["echo", "?\\x67it"]]),
        ("", []),
    ],
)
def test_a_line_is_read_as_a_shell_reads_it(line, read):
    assert words(line) == read


@pytest.mark.parametrize(
    "line",
    ["echo 'a", 'echo "a', "echo `a", "echo $(a", "f() { git push; }", "function f { ls; }", "case x in a) ls;; esac", "cat <<E\nx", "echo ${X:-$(id)}", "a \\"],
)
def test_what_cannot_be_taken_apart_is_not_guessed(line):
    assert commands_in(line) is None


def test_a_pipe_and_what_feeds_a_program_are_known():
    curl, tee, sh = commands_in("curl x | tee y | sh")
    assert [c.words[0].text for c in sh.piped_from] == ["curl", "tee"] and curl.piped_from == []
    assert commands_in("bash <<< 'ls'")[0].fed and commands_in("bash <<E\nls\nE")[0].fed
    assert [w.text for w in commands_in("cat < .env > out")[0].files] == [".env", "out"]
