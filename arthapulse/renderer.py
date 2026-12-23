"""Self-contained HTML5/Canvas/SVG interactive engine renderer for ArthaPulse."""

from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path
from typing import Any

_ASSETS = Path(__file__).parent / "assets"
_TOKEN = re.compile(r"@@(TITLE|SNAP_JSON|API_BASE|EMBED|LIVE_API)@@")


def _template() -> str:
    """Page shell with the stylesheet and script from arthapulse/assets/ put in place."""
    read = lambda name: (_ASSETS / name).read_text(encoding="utf-8")  # noqa: E731
    return read("engine.html").replace("@@CSS@@", read("engine.css")).replace("@@JS@@", read("engine.js"))


def render_engine_html(
    snapshot: dict[str, Any],
    live_api_base: str = "",
    embed_mode: bool = False,
    live_api_enabled: bool | None = None,
) -> str:
    """Render the complete ArthaPulse interactive quantitative engine HTML."""
    values = {
        "SNAP_JSON": json.dumps(snapshot, ensure_ascii=False).replace("</", "<\\/"),
        "API_BASE": json.dumps(live_api_base),
        "EMBED": "true" if embed_mode else "false",
        # Explicit flag prevents static GitHub Pages builds from issuing 404 /api/* fetches.
        "LIVE_API": "true" if (bool(live_api_base) if live_api_enabled is None else bool(live_api_enabled)) else "false",
        "TITLE": html_lib.escape(str(snapshot.get("meta", {}).get("title", "ArthaPulse"))),
    }
    return _TOKEN.sub(lambda m: values[m.group(1)], _template())


def write_engine_html(
    snapshot: dict[str, Any],
    out_path: str | Path,
    live_api_base: str = "",
    embed_mode: bool = False,
    live_api_enabled: bool | None = None,
) -> Path:
    """Render and write the interactive engine HTML view to disk using UTF-8."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    html = render_engine_html(
        snapshot,
        live_api_base=live_api_base,
        embed_mode=embed_mode,
        live_api_enabled=live_api_enabled,
    )
    dest.write_text(html, encoding="utf-8")
    return dest
