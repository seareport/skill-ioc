"""Regenerate the CLI reference block in README.md from the cyclopts app.

Usage:
    python scripts/update_readme.py          # rewrite the block in place
    python scripts/update_readme.py --check  # exit 1 if the block is stale
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent.parent
README = ROOT / "README.md"
START = "<!-- CLI:START -->"
END = "<!-- CLI:END -->"

sys.path.insert(0, str(ROOT))

from skill_ioc.__main__ import main_app  # noqa: E402


def render_cli_docs() -> str:
    md = main_app.generate_docs(output_format="markdown", heading_level=3)
    # the generated table of contents duplicates the **Commands** list
    md = re.sub(r"## Table of Contents\n\n.*?\n\n(?=\*\*Commands\*\*)", "", md, flags=re.DOTALL)
    return md.strip()


def updated_readme() -> str:
    block = f"{START}\n\n{render_cli_docs()}\n\n{END}"
    new, n = re.subn(f"{re.escape(START)}.*?{re.escape(END)}", block, README.read_text(), flags=re.DOTALL)
    if n != 1:
        raise ValueError(f"README.md must contain exactly one {START} … {END} pair")
    return new


def main() -> None:
    new = updated_readme()
    if "--check" in sys.argv:
        if new != README.read_text():
            print("README.md CLI block is stale; run scripts/update_readme.py", file=sys.stderr)
            sys.exit(1)
        return
    README.write_text(new)
    print(f"updated {README}")


if __name__ == "__main__":
    main()
