"""What Codex goes by besides what the phone chose: the person's own settings, and those of the project.

A project can bring settings (`.codex/config.toml`), rules (`.codex/rules`) and hooks. Codex takes them only in a folder it
was told to trust, and then they can allow a command or a tool without a question."""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Optional

logger = logging.getLogger(__name__)

ANSWER_SECONDS = 10.0
_SANDBOXES = {"read-only": "read_only", "workspace-write": "workspace_write", "danger-full-access": "full_access"}


@dataclass(frozen=True)
class CodexSettings:
    # The person's own choice for all of Codex, by the name the phone uses. None when they made none.
    sandbox: Optional[str] = None
    # Codex applies something of the project's.
    of_project: bool = False
    # The MCP servers by their names, the project's own among them. Without those of plugins.
    servers: Mapping[str, Any] = field(default_factory=dict)


async def settings_for(client: Any, cwd: Optional[str]) -> Optional[CodexSettings]:
    """What this connected Codex applies in `cwd`, None when it does not say."""
    try:
        from openai_codex.generated.v2_all import ConfigReadResponse

        await client.ready()
        asked = {"includeLayers": True, **({"cwd": cwd} if cwd else {})}
        said = await asyncio.wait_for(
            client._client.request("config/read", asked, response_model=ConfigReadResponse), ANSWER_SECONDS
        )
        layers = [layer.model_dump(by_alias=True, mode="json") for layer in said.layers]
        servers = said.config.model_dump(by_alias=True, mode="json").get("mcp_servers") or {}
        return replace(await asyncio.to_thread(_from_layers, layers), servers=servers)
    except Exception as exc:
        logger.info("Codex did not say which settings it goes by (%s)", type(exc).__name__)
        return None


def _from_layers(layers: list[Mapping[str, Any]]) -> CodexSettings:
    """The layers come with the strongest first. One that Codex leaves out has a reason with it."""
    sandbox, of_project = None, False
    for layer in layers:
        if layer.get("disabledReason"):
            continue
        name, config = layer["name"], layer.get("config") or {}
        if name["type"] == "project":
            of_project = of_project or bool(config) or _has_more(name.get("dotCodexFolder"))
        elif sandbox is None:
            # Not one of the project's: the phone would show less access than there is.
            sandbox = _SANDBOXES.get(config.get("sandbox_mode"))
    return CodexSettings(sandbox, of_project)


def _has_more(folder: Optional[str]) -> bool:
    """Rules and hooks are files of their own, which no layer shows."""
    if not folder:
        return False
    if os.path.exists(os.path.join(folder, "hooks.json")):
        return True
    try:
        return any(name.endswith(".rules") for name in os.listdir(os.path.join(folder, "rules")))
    except OSError:
        return False
