#!/usr/bin/env python3
"""Configure MatRL XML tool-call extraction, then run ``transformers serve``."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


XML_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool_calls": {
            "type": "array",
            "x-regex-iterator": r"<tool_call>\s*(.*?)\s*</tool_call>",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "x-regex": r"<function=([^>]+)>",
                    },
                    "arguments": {
                        "type": "object",
                        "x-regex-key-value": (
                            r"<parameter=(?P<key>[^>]+)>\s*"
                            r"(?P<value>.*?)\s*</parameter>"
                        ),
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["name", "arguments"],
            },
        }
    },
}


def configure_xml_tool_schema(model_dir: Path, *, enabled: bool) -> bool:
    """Enable or disable the MatRL schema; return whether the file changed."""
    config_path = model_dir / "tokenizer_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing tokenizer config: {config_path}")

    config = json.loads(config_path.read_text())
    original = dict(config)
    backup = model_dir / "tokenizer_config.json.before-matrl-xml"
    if enabled:
        if not backup.exists():
            shutil.copy2(config_path, backup)
        config["stc_token"] = "<tool_call>"
        config["etc_token"] = "</tool_call>"
        config["response_schema"] = XML_RESPONSE_SCHEMA
    else:
        base = json.loads(backup.read_text()) if backup.exists() else {}
        managed = {
            "stc_token": "<tool_call>",
            "etc_token": "</tool_call>",
            "response_schema": XML_RESPONSE_SCHEMA,
        }
        for key, value in managed.items():
            if config.get(key) != value:
                continue
            if key in base:
                config[key] = base[key]
            else:
                config.pop(key)

    if config == original:
        return False
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local MatRL model directory")
    parser.add_argument(
        "--no-xml-tool-schema",
        action="store_true",
        help="disable XML-to-OpenAI tool-call extraction (enabled by default)",
    )
    args, serve_args = parser.parse_known_args()

    enabled = not args.no_xml_tool_schema
    changed = configure_xml_tool_schema(args.model, enabled=enabled)
    state = "enabled" if enabled else "disabled"
    print(f"MatRL XML tool-call schema: {state}{' (updated)' if changed else ''}")

    executable = Path(sys.executable).with_name("transformers")
    if not executable.exists():
        executable = Path(shutil.which("transformers") or "transformers")
    command = [str(executable), "serve", str(args.model), *serve_args]
    raise SystemExit(subprocess.run(command, check=False).returncode)


if __name__ == "__main__":
    main()
