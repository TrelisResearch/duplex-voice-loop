"""Hackable local tool registry for duplex-voice-loop.

Add your own tools by decorating any Python function with `@registry.register(...)`
or appending to `build_default_tools()`. Tools execute asynchronously on a worker pool
so the 80 ms Duplex-Text-1 voice loop never blocks while a tool runs.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[dict[str, Any]], dict[str, Any]]

    def to_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry mapping tool names to JSON schemas and local Python callables."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> Callable[[Callable[[dict[str, Any]], dict[str, Any]]], Callable[[dict[str, Any]], dict[str, Any]]]:
        def _wrap(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[dict[str, Any]], dict[str, Any]]:
            self._tools[name] = RegisteredTool(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
            )
            return fn

        return _wrap

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_schema() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool: {name}", "available_tools": self.names()}
        try:
            res = tool.fn(dict(arguments or {}))
            if isinstance(res, dict):
                return res
            return {"result": res}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}", "tool": name}


def build_default_tools(*, notes_dir: Path | None = None) -> ToolRegistry:
    """Create the default set of local Mac voice assistant tools."""
    reg = ToolRegistry()
    notes_root = notes_dir or (Path.cwd() / "notes")

    @reg.register(
        name="get_current_time",
        description="Get the current local date and time on this Mac.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    def _get_current_time(_args: dict[str, Any]) -> dict[str, Any]:
        now = _dt.datetime.now().astimezone()
        return {
            "local_time": now.strftime("%I:%M %p").lstrip("0"),
            "date": now.strftime("%A, %B %d, %Y"),
            "timezone": now.tzname() or "local",
        }

    @reg.register(
        name="get_weather",
        description="Get sample weather conditions for a city from the local demo table.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Dublin or San Francisco."}},
            "required": ["city"],
        },
    )
    def _get_weather(args: dict[str, Any]) -> dict[str, Any]:
        city = str(args.get("city") or "Dublin").strip()
        # Local table works completely offline; swap in an API call if you want live weather.
        table = {
            "dublin": {"city": "Dublin", "temp_c": 13, "condition": "partly cloudy with a light breeze"},
            "london": {"city": "London", "temp_c": 15, "condition": "overcast with light showers"},
            "new york": {"city": "New York", "temp_c": 18, "condition": "clear and sunny"},
            "san francisco": {"city": "San Francisco", "temp_c": 16, "condition": "cool with coastal fog"},
            "paris": {"city": "Paris", "temp_c": 17, "condition": "mild with scattered clouds"},
            "tokyo": {"city": "Tokyo", "temp_c": 20, "condition": "clear skies"},
        }
        return table.get(city.lower(), {"city": city, "temp_c": 16, "condition": "mild and mostly clear"})

    @reg.register(
        name="lookup_order",
        description="Read sample order details, delivery status, and return eligibility. The retailer handles refunds and replacements.",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Compact order ID such as NW4821."}},
            "required": ["order_id"],
        },
    )
    def _lookup_order(args: dict[str, Any]) -> dict[str, Any]:
        oid = re.sub(r"[\s-]+", "", str(args.get("order_id") or "").upper())
        if oid == "NW4821":
            return {
                "order_id": oid,
                "item": "Ceramic Table Lamp",
                "amount_usd": 68.00,
                "status": "delivered_yesterday",
                "eligible_for_refund_or_replacement": True,
            }
        if oid != "33105":
            return {"order_id": oid, "error": "No matching sample order. Ask the caller to repeat the order ID."}
        return {
            "order_id": oid,
            "item": "Linen Throw Blanket",
            "amount_usd": 54.00,
            "status": "out_for_delivery_today_2pm_to_5pm",
            "eligible_for_refund_or_replacement": True,
        }

    @reg.register(
        name="save_note",
        description="Save a local text file when the caller explicitly asks for a note. This only writes to the Mac.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title for the note."},
                "body": {"type": "string", "description": "Content to save."},
            },
            "required": ["title", "body"],
        },
    )
    def _save_note(args: dict[str, Any]) -> dict[str, Any]:
        title = str(args.get("title") or "voice-note").strip()
        body = str(args.get("body") or "").strip()
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", title.lower()).strip("-") or "voice-note"
        notes_root.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = notes_root / f"{stamp}-{slug[:40]}.txt"
        out_path.write_text(f"{title}\n\n{body}\n", encoding="utf-8")
        return {"saved": True, "path": str(out_path), "title": title}

    @reg.register(
        name="end_call",
        description="End the voice call after the caller explicitly says goodbye.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    def _end_call(_args: dict[str, Any]) -> dict[str, Any]:
        return {"ended": True}

    return reg


def format_tool_call_brief(name: str, arguments: dict[str, Any]) -> str:
    return f"{name}({json.dumps(arguments, ensure_ascii=False)})"
