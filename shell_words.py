"""Reads a command line the way a POSIX shell does, as far as that can be done without running it: which programs it starts
and with which words. `git "push"`, `g''it push` and `git -C . push` are all the same to a shell, and a pattern over the
text sees three different ones.

A word can hold something only the shell can fill in, such as a variable. Such a word is not `sure`, and whoever decides
by it has to take it for the worst. A line that cannot be taken apart gives None."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Word:
    text: str = ""
    sure: bool = True
    # The lines inside it that the shell runs to fill it in.
    runs: list[str] = field(default_factory=list)


@dataclass
class Command:
    """One program with its words, assignments and redirections left out."""

    words: list[Word] = field(default_factory=list)
    # Files it reads or writes by redirection.
    files: list[Word] = field(default_factory=list)
    # The programs before it in its pipe, the nearest last.
    piped_from: list["Command"] = field(default_factory=list)
    # Its input is written in the line itself (`<<`, `<<<`).
    fed: bool = False


# They stand where a program would, and one follows them.
_LEADING = frozenset({"if", "then", "elif", "else", "do", "while", "until", "!", "{", "time"})
_CLOSING = frozenset({"fi", "done", "}"})
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*\+?=")
_BRACES = re.compile(r"\{[^{}]*(,|\.\.)[^{}]*\}")


class _Unreadable(Exception):
    pass


def commands_in(line: str) -> Optional[list[Command]]:
    try:
        return _Reader(line).all()
    except (_Unreadable, RecursionError):
        return None


class _Reader:
    def __init__(self, line: str) -> None:
        self.line = line.replace("\\\n", "")
        self.at = 0
        self.found: list[Command] = []
        self.heredocs: list[tuple[str, bool]] = []

    def all(self) -> list[Command]:
        command, pipe = Command(), []
        plain = True  # nothing of this command was read yet
        while True:
            self._blanks()
            char = self._peek()
            if char == "" or char in "\n;&|()":
                operator = self._operator()
                if operator == "(" and command.words:
                    raise _Unreadable  # a function is made
                if command.words or command.files:
                    self._keep(command, pipe)
                pipe = [*pipe, command] if operator in ("|", "|&") and command.words else []
                command, plain = Command(), True
                if operator == "":
                    if self.heredocs:
                        raise _Unreadable
                    return self.found
                continue
            if char == "#":
                self.at = self._find_line_end()
                continue
            redirection = re.compile(r"(\d*|&)(>>|>\||>&|<<<|<<-?|<>|<&|>|<)").match(self.line, self.at)
            if redirection and not self.line.startswith(("<(", ">("), self.at):
                self._redirect(command, redirection)
                continue
            word, quoted = self._word()
            if plain and not quoted and word.sure:
                if word.text in _LEADING:
                    continue
                if word.text in _CLOSING:
                    continue
                if word.text == "for":
                    self._skip_for()
                    continue
                if word.text in ("case", "function", "select", "coproc"):
                    raise _Unreadable
            if not command.words and _ASSIGNMENT.match(word.text):
                # What it is filled with is run all the same.
                self._run_inside(word)
                continue
            plain = False
            command.words.append(word)

    def _keep(self, command: Command, pipe: list[Command]) -> None:
        command.piped_from = pipe
        self.found.append(command)
        for word in (*command.words, *command.files):
            self._run_inside(word)

    def _run_inside(self, word: Word) -> None:
        for line in word.runs:
            inner = commands_in(line)
            if inner is None:
                raise _Unreadable
            self.found.extend(inner)

    # -- pieces ----------------------------------------------------------------------------------------------------------

    def _peek(self) -> str:
        return self.line[self.at : self.at + 1]

    def _blanks(self) -> None:
        while self._peek() in (" ", "\t", "\r") and self._peek():
            self.at += 1

    def _find_line_end(self) -> int:
        end = self.line.find("\n", self.at)
        return len(self.line) if end < 0 else end

    def _operator(self) -> str:
        for operator in ("&&", "||", "|&", ";;", "\n", ";", "&", "|", "(", ")"):
            if self.line.startswith(operator, self.at):
                self.at += len(operator)
                if operator == "\n":
                    self._skip_heredocs()
                return operator
        return ""

    def _skip_heredocs(self) -> None:
        for end_word, tabs in self.heredocs:
            while True:
                if self.at >= len(self.line):
                    raise _Unreadable
                end = self._find_line_end()
                row, self.at = self.line[self.at : end], min(end + 1, len(self.line))
                if (row.lstrip("\t") if tabs else row) == end_word:
                    break
        self.heredocs = []

    def _redirect(self, command: Command, found: re.Match) -> None:
        self.at = found.end()
        operator = found[2]
        self._blanks()
        target, _ = self._word()
        if operator.startswith("<<") and operator != "<<<":
            self.heredocs.append((target.text, operator == "<<-"))
        elif operator == "<<<":
            self._run_inside(target)
        else:
            command.files.append(target)
        command.fed = command.fed or operator.startswith("<<")

    def _skip_for(self) -> None:
        """`for name in words` runs nothing but what fills in the words."""
        self._blanks()
        while self._peek() and self._peek() not in ";\n":
            word, _ = self._word()
            self._run_inside(word)
            self._blanks()

    def _word(self) -> tuple[Word, bool]:
        word, quoted, bare = Word(), False, ""
        while True:
            char = self._peek()
            if char == "" or char in " \t\r\n;&|()<>" and not self.line.startswith(("<(", ">("), self.at):
                break
            if char == "'":
                end = self.line.find("'", self.at + 1)
                if end < 0:
                    raise _Unreadable
                word.text += self.line[self.at + 1 : end]
                self.at, quoted = end + 1, True
            elif char == '"':
                self.at, quoted = self.at + 1, True
                while self._peek() != '"':
                    if self._peek() == "":
                        raise _Unreadable
                    if self._peek() == "\\" and self.line[self.at + 1 : self.at + 2] in ("$", "`", '"', "\\"):
                        word.text += self.line[self.at + 1]
                        self.at += 2
                    elif self._peek() in "$`":
                        self._filled_in(word)
                    else:
                        word.text += self._peek()
                        self.at += 1
                self.at += 1
            elif char == "\\":
                if self.at + 1 >= len(self.line):
                    raise _Unreadable
                word.text += self.line[self.at + 1]
                self.at, quoted = self.at + 2, True
            elif char in "$`":
                self._filled_in(word)
            elif char in "<>":
                self.at += 1
                word.sure = False
                word.runs.append(self._bracketed())
            else:
                word.text += char
                bare += char
                self.at += 1
        if self._peek() == "(" and word.text and not quoted:
            raise _Unreadable  # `name()`, or a pattern of zsh's
        if not (word.text or quoted or word.runs or not word.sure):
            raise _Unreadable
        if _BRACES.search(bare):
            word.sure = False
        return word, quoted

    def _filled_in(self, word: Word) -> None:
        """What starts at a `$` or a backquote."""
        rest = self.line[self.at :]
        if rest.startswith("`"):
            end = self.line.find("`", self.at + 1)
            if end < 0:
                raise _Unreadable
            word.runs.append(self.line[self.at + 1 : end].replace("\\`", "`"))
            self.at, word.sure = end + 1, False
        elif rest.startswith("$(("):
            end = self.line.find("))", self.at)
            if end < 0:
                raise _Unreadable
            if "$(" in self.line[self.at + 3 : end] or "`" in self.line[self.at + 3 : end]:
                raise _Unreadable
            self.at, word.sure = end + 2, False
        elif rest.startswith("$("):
            self.at += 1
            word.runs.append(self._bracketed())
            word.sure = False
        elif rest.startswith("${"):
            end = self.line.find("}", self.at)
            if end < 0 or "$(" in self.line[self.at + 2 : end] or "`" in self.line[self.at + 2 : end]:
                raise _Unreadable
            self.at, word.sure = end + 1, False
        elif re.match(r"\$(['\"]|\w|[@*#?$!-])", rest):
            if rest[1] in "'\"":
                self.at += 1  # `$'..'` and `$".."` are the quotes with more signs in them
                word.sure = False
            else:
                self.at += len(re.match(r"\$(\w+|.)", rest)[0])
                word.sure = False
        else:
            word.text += "$"
            self.at += 1

    def _bracketed(self) -> str:
        """The line between the bracket here and the one that closes it."""
        start = self.at + 1
        depth, quote = 0, ""
        while self.at < len(self.line):
            char = self.line[self.at]
            if quote:
                if char == "\\" and quote == '"':
                    self.at += 1
                elif char == quote:
                    quote = ""
            elif char in "'\"":
                quote = char
            elif char == "\\":
                self.at += 1
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    self.at += 1
                    return self.line[start : self.at - 1]
            self.at += 1
        raise _Unreadable
