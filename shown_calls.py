"""What a card shows of a call beside the call itself, which ids may name one, and what counts as an answer to it."""
from __future__ import annotations

import os
import re
from typing import Any, Optional

# The one tool by which Claude puts a question to the person. Known by its name alone: any other tool can have fields that
# look the same and say what they like, while it does something else.
QUESTION_TOOL = "AskUserQuestion"
PLAN_TOOL = "ExitPlanMode"

CHANGED_MEANWHILE = "This has changed since it was shown here, so nothing was allowed. It is asked again as it is now."

# The field of a tool that names the file it works on.
_FILE_FIELDS = {
    "Edit": "file_path", "MultiEdit": "file_path", "Write": "file_path", "Read": "file_path", "NotebookEdit": "notebook_path",
}
LEADS_TO = "leads_to"
FOLDER = "folder"
# The permission mode after an Allow on a plan, on its card when that is not the one that asks.
THEN = "then"
_MAX_PLAN_BYTES = 1024 * 1024

# An id this long is a random one, as Anthropic's `toolu_…` are. A short one, such as `call_0`, comes from a program that
# counts, and it comes again: an old Allow under it could meet a new question.
_RANDOM_ID = re.compile(r"[A-Za-z0-9_-]{20,200}")


def unlike_a_question(tool: Any, tool_input: Any) -> Any:
    """A call's input as it goes to a phone. An older one takes every call with a list of `questions` for the question tool:
    it shows only them, and the answer to one would count as a yes to the call. So in any other tool they go by number."""
    questions = tool_input.get("questions") if isinstance(tool_input, dict) else None
    if tool == QUESTION_TOOL or not isinstance(questions, list) or not questions:
        return tool_input
    return {**tool_input, "questions": {str(n): question for n, question in enumerate(questions, 1)}}


def is_an_answer_to(tool: Any, message: str) -> bool:
    """Whether an Allow with these words can be one for this tool: words answer a question, and no words allow a call."""
    return bool(message.strip()) == (tool == QUESTION_TOOL)


def is_one_of_a_kind(call_id: Any) -> bool:
    return isinstance(call_id, str) and _RANDOM_ID.fullmatch(call_id) is not None


def leads_to(path: str, cwd: Optional[str], *, itself: bool = False, real_cwd: Optional[str] = None) -> Optional[str]:
    """The file or folder that is meant when `path` or a folder in it is a link, None when it is what it looks like.
    `itself` is for a file that is deleted: then the link goes, and not what it points at. `real_cwd` is where the
    project's own folder led when the session began: it can be a link as well, and be swapped since."""
    path = os.path.join(cwd or "/", path)
    folder, name = os.path.split(path)
    real = os.path.join(os.path.realpath(folder), name) if itself else os.path.realpath(path)
    expected = os.path.normpath(path)
    # How the project's own folder is reached is no news.
    home = (real_cwd or os.path.realpath(cwd)) if cwd else "/"
    for root in {os.path.normpath(cwd), home} if cwd else ():
        if (expected + "/").startswith(root.rstrip("/") + "/"):
            expected = os.path.normpath(os.path.join(home, os.path.relpath(expected, root)))
            break
    return real if real != expected else None


def shown_input(tool: Any, tool_input: Any, cwd: Optional[str], *, runs_in: Optional[str] = None) -> Any:
    """What the card gets of a call by Claude: its input, and where its file really lies when a link hides that, or
    `runs_in`, the folder of a command when that is not the chat's own. A plan as its file has it now, which is what Claude
    goes by once it is allowed. Only for the card. The call itself stays as it is. Reads the disk."""
    if not isinstance(tool_input, dict):
        return tool_input
    if tool == PLAN_TOOL:
        return _plan_now(tool_input)
    if tool == "Bash":
        shown = {name: value for name, value in tool_input.items() if name != FOLDER}
        return {**shown, FOLDER: runs_in} if runs_in is not None else shown
    field = _FILE_FIELDS.get(tool) if isinstance(tool, str) else None
    if field is None:
        return tool_input
    # One that came with the call would pass for ours.
    shown = {name: value for name, value in tool_input.items() if name != LEADS_TO}
    path = tool_input.get(field)
    try:
        target = leads_to(os.path.expanduser(path), cwd) if isinstance(path, str) and path else None
    except (OSError, ValueError):
        return shown
    return {**shown, LEADS_TO: target} if target is not None else shown


def _plan_now(tool_input: dict[str, Any]) -> dict[str, Any]:
    """Claude Code names the file itself, whatever Claude gives with the call."""
    tool_input = {name: value for name, value in tool_input.items() if name != THEN}
    path = tool_input.get("planFilePath")
    if not isinstance(path, str) or not os.path.isabs(path):
        return tool_input
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > _MAX_PLAN_BYTES:
            return tool_input
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            plan = f.read()
    except OSError:
        return tool_input
    return {**tool_input, "plan": plan} if plan.strip() else tool_input
