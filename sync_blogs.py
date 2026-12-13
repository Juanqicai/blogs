"""Build static blogs-data.js (and copy referenced assets when targeting a separate output dir)."""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path

DEFAULT_SOURCE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "blogs-data.js"
EXCLUDED_DIRS = {".git", ".vscode", ".github", "__pycache__", "node_modules", "assets"}
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)]+)\)")
HTML_IMAGE_RE = re.compile(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)
HTML_VIDEO_RE = re.compile(r'<video\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)
HTML_SOURCE_RE = re.compile(r'<source\b[^>]*\bsrc=["\']([^"\']+)["\']', re.IGNORECASE)


def should_skip_dir(name: str) -> bool:
    """Skip hidden, template, staging, and asset directories."""
    return name in EXCLUDED_DIRS or name.startswith((".", "_"))


def extract_title(content: str, fallback: str) -> str:
    """Extract the first level-1 Markdown heading outside code fences."""
    in_fence = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^#\s+(.+?)\s*$", stripped)
        if match:
            return match.group(1)
    return fallback


def _collect_git_metadata(source_dir: Path) -> tuple[dict[str, int], set[str]]:
    """Return committed mtimes (ms) and dirty/untracked Markdown paths when inside a Git repo."""
    if not (source_dir / ".git").exists():
        return {}, set()

    commit_times: dict[str, int] = {}
    dirty_paths: set[str] = set()
    try:
        log_proc = subprocess.run(
            ["git", "-c", "core.quotePath=false", "-C", str(source_dir), "log", "--name-only", "--format=__COMMIT__:%ct"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if log_proc.returncode == 0:
            current_ms = 0
            for raw_line in log_proc.stdout.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("__COMMIT__:"):
                    current_ms = int(line.split(":", 1)[1]) * 1000
                    continue
                rel = line.replace("\\", "/")
                if current_ms and rel.lower().endswith(".md") and rel not in commit_times:
                    commit_times[rel] = current_ms

        status_proc = subprocess.run(
            ["git", "-c", "core.quotePath=false", "-C", str(source_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if status_proc.returncode == 0:
            for raw_line in status_proc.stdout.splitlines():
                if len(raw_line) < 4:
                    continue
                path_part = raw_line[3:].strip().strip('"')
                if " -> " in path_part:
                    path_part = path_part.split(" -> ", 1)[1].strip().strip('"')
                dirty_paths.add(path_part.replace("\\", "/"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}, set()

    return commit_times, dirty_paths


def collect_markdown_files(source_dir: Path) -> list[dict[str, object]]:
    """Collect all non-excluded Markdown files under source_dir."""
    entries: list[dict[str, object]] = []
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    commit_times, dirty_paths = _collect_git_metadata(source_dir)

    for path in sorted(source_dir.rglob("*.md")):
        rel = path.relative_to(source_dir)
        if any(should_skip_dir(part) for part in rel.parts[:-1]):
            continue
        if rel.name.startswith("_"):
            continue
        rel_posix = rel.as_posix()
        content = path.read_text(encoding="utf-8", errors="replace")
        stat_ms = int(path.stat().st_mtime * 1000)
        mtime_ms = stat_ms if rel_posix in dirty_paths else commit_times.get(rel_posix, stat_ms)
        entries.append(
            {
                "path": rel_posix,
                "title": extract_title(content, path.stem),
                "mtime": mtime_ms,
                "content": content,
            }
        )

    entries.sort(key=lambda item: (str(item["path"]) != "README.md", str(item["path"]).lower()))
    return entries


def _resolve_local_target(doc_dir: str, raw: str) -> str | None:
    """Normalize a local relative reference against doc_dir, ignoring remote URLs."""
    cleaned = urllib.parse.unquote(raw.strip()).split("#")[0].split("?")[0].replace("\\", "/")
    if not cleaned or cleaned.startswith(("http://", "https://", "data:")):
        return None
    resolved = posixpath.normpath(posixpath.join(doc_dir, cleaned))
    return None if resolved.startswith("../") else resolved


def collect_referenced_assets(entries: list[dict[str, object]]) -> set[str]:
    """Resolve relative local asset paths referenced by Markdown documents."""
    refs: set[str] = set()
    for entry in entries:
        doc_dir = posixpath.dirname(str(entry["path"]))
        content = str(entry["content"])
        media_targets = (
            MD_IMAGE_RE.findall(content)
            + HTML_IMAGE_RE.findall(content)
            + HTML_VIDEO_RE.findall(content)
            + HTML_SOURCE_RE.findall(content)
        )
        for raw in media_targets:
            resolved = _resolve_local_target(doc_dir, raw)
            if resolved:
                refs.add(resolved)

        for raw in MD_LINK_RE.findall(content):
            resolved = _resolve_local_target(doc_dir, raw)
            if resolved and resolved.startswith("assets/") and not resolved.lower().endswith(".md"):
                refs.add(resolved)
    return refs


def sync_assets(source_dir: Path, site_dir: Path, asset_rel_paths: set[str]) -> int:
    """Copy referenced assets when outputting to another directory; keep source assets untouched in-place."""
    if site_dir.resolve() == source_dir.resolve():
        return sum(1 for rel in asset_rel_paths if (source_dir / rel).is_file())

    assets_root = site_dir / "assets"
    if assets_root.exists():
        shutil.rmtree(assets_root)

    copied = 0
    for rel in sorted(asset_rel_paths):
        src = source_dir / rel
        if not src.is_file():
            continue
        dst = site_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return copied


def write_static_bundle(source_dir: Path, output_file: Path) -> tuple[int, int]:
    """Write blogs-data.js and sync referenced static assets."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    entries = collect_markdown_files(source_dir)
    asset_refs = collect_referenced_assets(entries)
    copied_assets = sync_assets(source_dir, output_file.parent, asset_refs)

    payload = json.dumps(entries, ensure_ascii=False).replace("</", "<\\/")
    output_file.write_text(f"window.BLOGS_DATA = {payload};\n", encoding="utf-8")
    return len(entries), copied_assets


def watch_loop(source_dir: Path, output_file: Path, interval: float) -> None:
    """Poll source_dir and regenerate static bundle when Markdown files change."""
    last_snapshot: dict[str, int] | None = None
    while True:
        current_snapshot: dict[str, int] = {}
        for path in source_dir.rglob("*.md"):
            rel = path.relative_to(source_dir)
            if any(should_skip_dir(part) for part in rel.parts[:-1]) or rel.name.startswith("_"):
                continue
            current_snapshot[rel.as_posix()] = path.stat().st_mtime_ns
        if current_snapshot != last_snapshot:
            docs_count, assets_count = write_static_bundle(source_dir, output_file)
            print(f"[sync_blogs] synced {docs_count} markdown files, {assets_count} assets -> {output_file}")
            last_snapshot = current_snapshot
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static blogs-data.js and assets")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Blogs directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JS file")
    parser.add_argument("--watch", action="store_true", help="Watch source directory for changes")
    parser.add_argument("--interval", type=float, default=1.5, help="Watch poll interval seconds")
    args = parser.parse_args()

    if args.watch:
        watch_loop(args.source, args.output, args.interval)
    else:
        docs_count, assets_count = write_static_bundle(args.source, args.output)
        print(f"[sync_blogs] synced {docs_count} markdown files, {assets_count} assets -> {args.output}")


if __name__ == "__main__":
    main()
