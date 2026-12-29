"""Makes both PDFs with Google Chrome:  python3 build.py"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import brief
import comprehensive

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def build(name: str, title: str, body: str) -> None:
    out = HERE.parent / f"FR5_overview_{name}.pdf"
    head = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f'<base href="{HERE.as_uri()}/"><link rel="stylesheet" href="style.css">'
        f'<style>@page {{ @bottom-left {{ content: "{title}"; }} }}</style></head>'
    )
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "page.html"
        page.write_text(f'{head}<body class="{name}">{body}</body></html>')
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-first-run",
             f"--user-data-dir={folder}/profile", "--allow-file-access-from-files",
             "--no-pdf-header-footer", "--generate-pdf-document-outline",
             f"--print-to-pdf={out}", page.as_uri()],
            check=True, capture_output=True, timeout=90,
        )  # fmt: skip
    print(out)


if __name__ == "__main__":
    build("comprehensive", comprehensive.TITLE, comprehensive.BODY)
    build("brief", brief.TITLE, brief.BODY)
