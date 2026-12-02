"""Download a small public-domain text for pretraining.

The default corpus is Charlotte Perkins Gilman's "The Yellow Wallpaper" (1892),
Project Gutenberg ebook 1952. It is short enough for a CPU smoke test. A
bundled excerpt is used only when every mirror fails.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

GUTENBERG_URLS = (
    "https://gutenberg.pglaf.org/1/9/5/1952/1952-0.txt",
    "https://mirror.csclub.uwaterloo.ca/gutenberg/1/9/5/1952/1952-0.txt",
    "https://www.gutenberg.org/files/1952/1952-0.txt",
    "https://www.gutenberg.org/cache/epub/1952/pg1952.txt",
)

USER_AGENT = "llm-from-scratch/0.1 (educational pretraining; local)"


def download(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download `url` to `dest`. An existing non-empty file is left in place."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    written = 0
    total_header = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as handle:
            length = response.headers.get("Content-Length")
            if length and length.isdigit():
                total_header = int(length)
            next_report = 32 * 1024 * 1024
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if total_header and written >= next_report:
                    print(
                        f"  downloading {dest.name}: {written / 1e6:.0f} / {total_header / 1e6:.0f} MB",
                        flush=True,
                    )
                    next_report += 32 * 1024 * 1024
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    if written == 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"download of {url} produced an empty file")
    temporary.replace(dest)
    return dest


def strip_gutenberg_boilerplate(text: str) -> str:
    """Drop the Project Gutenberg header and license footer when they are present."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_marker = "*** START OF"
    end_marker = "*** END OF"
    start = text.find(start_marker)
    if start != -1:
        newline = text.find("\n", start)
        text = text[newline + 1 :] if newline != -1 else text
    end = text.find(end_marker)
    if end != -1:
        text = text[:end]
    return text.strip()


def bundled_excerpt() -> str:
    path = Path(__file__).with_name("fallback_corpus.txt")
    return path.read_text(encoding="utf-8")


def load_public_domain_text(cache_dir: Path | str, max_chars: int | None = None) -> tuple[str, str]:
    """Return `(text, source)` where source is a path or the word `bundled-excerpt`.

    `max_chars` truncates after the Gutenberg boilerplate is removed, which
    keeps a CPU smoke run small without changing the downloader.
    """
    cache_dir = Path(cache_dir)
    dest = cache_dir / "yellow_wallpaper.txt"
    source = str(dest)
    if not (dest.exists() and dest.stat().st_size > 0):
        last_error: Exception | None = None
        for url in GUTENBERG_URLS:
            try:
                download(url, dest)
                last_error = None
                break
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                last_error = exc
        if not dest.exists() or dest.stat().st_size == 0:
            text = bundled_excerpt()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            source = "bundled-excerpt"
            print(f"Corpus download failed ({last_error}). Using the bundled public-domain excerpt.")
    text = strip_gutenberg_boilerplate(dest.read_text(encoding="utf-8", errors="replace"))
    if max_chars is not None:
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        text = text[:max_chars]
    return text, source
