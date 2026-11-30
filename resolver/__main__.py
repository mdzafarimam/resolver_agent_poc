"""CLI: ``python -m resolver "text with {{placeholders}}"`` (no text: runs an interactive chat).

In chat mode, type a line with ``{{placeholders}}`` and press Enter. If the agent needs an input
that neither the text nor its tool results provide, it asks you for it right there in the chat,
then uses your answer to find the matching data. Type ``exit``/``quit`` to leave.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .agent import resolve_interactive

SAMPLE = (
    "Hi {{employee_name}} ({{employee_email}}), employee E102, hired on {{hire_date}}. "
    "You report to {{manager_name}} in the {{department_name}} department. "
    "Your laptop {{product_name}} (SKU P-100) costs {{product_price}} USD with "
    "{{warranty_months}} months of warranty."
)


def _print_result(text: str, r) -> None:
    print("INPUT :", text)
    print("OUTPUT:", r.text)
    if r.trace:
        print("\nTool calls:")
        for t in r.trace:
            print(f"  {t['tool']}({json.dumps(t['arguments'])})")
    print("\nValues:", json.dumps(r.values, indent=2))
    if r.unresolved:
        print("Unresolved:", r.unresolved)
    if r.error:
        print("Error:", r.error)


def _chat(config: str) -> None:
    print("Resolver chat. Type a line with {{placeholders}}; 'exit' to quit.")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line.lower() in {"exit", "quit"}:
            break
        r = asyncio.run(resolve_interactive(line, config))
        _print_result(line, r)


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Resolve {{placeholders}} from CSV/JSON sources.")
    p.add_argument("text", nargs="?", default=None, help="text to resolve; omit for chat mode")
    p.add_argument("--config", default=str(root / "config" / "resolvers.json"))
    p.add_argument(
        "--sample", action="store_true", help="resolve the built-in sample text once, no chat"
    )
    a = p.parse_args()

    if a.text is None and not a.sample:
        _chat(a.config)
        return

    text = SAMPLE if a.sample else a.text
    r = asyncio.run(resolve_interactive(text, a.config))
    _print_result(text, r)


if __name__ == "__main__":
    main()
