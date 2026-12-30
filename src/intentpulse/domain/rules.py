from __future__ import annotations

from typing import Any

DEFAULT_BACKBONE = "minishlab/potion-multilingual-128M"


def format_intent_rule_text(defn: dict[str, Any]) -> str:
    """Format a dynamic workflow intent definition into a canonical text representation."""
    key = str(defn.get("key") or defn.get("id") or "").replace("_", " ").strip()
    label = str(defn.get("label") or "").strip()
    desc = str(defn.get("description") or "").strip()
    parts = [p for p in (label, desc) if p]
    if not parts:
        return key
    if key and key.lower() not in " ".join(parts).lower():
        parts.insert(0, key)
    return ": ".join(parts)
