from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


ASK_TOOL_CLASS_NAMES = {
    "recipe.article_rag.ask_tool.AskTool",
}


def load_article_rag_tool_config(tool_config_path: str | None) -> dict[str, Any] | None:
    if not tool_config_path:
        return None

    config_path = Path(tool_config_path)
    if not config_path.exists():
        return None

    tools_config = OmegaConf.load(config_path)
    tools = getattr(tools_config, "tools", None)
    if tools is None:
        return None

    for tool in tools:
        class_name = str(getattr(tool, "class_name", ""))
        if class_name not in ASK_TOOL_CLASS_NAMES:
            continue
        return OmegaConf.to_container(tool.config, resolve=True)
    return None
