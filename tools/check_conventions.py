"""House and project convention checks. Mechanical, not prose.

Run by ``make conventions``. Exits non-zero if anything is found, so it gates CI.

House rules:
* no em dashes (use colons, parentheses, commas, or hyphens);
* uv, never pip (``pip install ...``);
* notebooks are numbered 01 to 06, in order.

Project rule:
* EMBEDDINGS-LOCAL-ONLY: no remote embedding endpoint or API key may be
  configured, in a config file or in code. Code must not leave the box.

This file excludes itself from the scans, since it necessarily spells out the very
patterns it looks for.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()

TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".cfg"}
EXTRA_FILES = {"Makefile"}
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    ".llm",
    ".agents",
    "agent",
    "data",
    "outputs",
    "__pycache__",
    ".ipynb_checkpoints",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    ".slopo",
    "node_modules",
}

EM_DASH = "\u2014"
PIP_INSTALL = re.compile(r"(?<!uv )\bpip[0-9]*\s+install\b")
REMOTE_PREFIXES = (
    "openai/",
    "azure/",
    "anthropic/",
    "cohere/",
    "voyage/",
    "jina_ai/",
    "gemini/",
    "mistral/",
    "together/",
    "fireworks/",
    "deepinfra/",
    "huggingface/",
)
REMOTE_IMPORT = re.compile(
    r"^\s*(?:import|from)\s+(openai|cohere|voyageai|litellm)\b", re.MULTILINE
)
REMOTE_KEY = re.compile(r"\b(?:OPENAI|COHERE|VOYAGE|JINA|ANTHROPIC)_API_KEY\s*=\s*['\"][^'\"]+")


def _is_excluded(path: Path) -> bool:
    return any(part in EXCLUDE_DIRS for part in path.parts)


def iter_text_files() -> list[Path]:
    """Tracked text files worth scanning, excluding generated dirs and this file."""
    files: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or _is_excluded(path.relative_to(REPO_ROOT)):
            continue
        if path.resolve() == SELF:
            continue
        if path.suffix in TEXT_SUFFIXES or path.name in EXTRA_FILES:
            files.append(path)
    return files


def iter_notebook_sources() -> list[tuple[Path, str]]:
    """Each notebook's concatenated source cells (never its outputs)."""
    out: list[tuple[Path, str]] = []
    for path in (REPO_ROOT / "notebooks").glob("*.ipynb"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        cells = data.get("cells", []) if isinstance(data, dict) else []
        source = "\n".join(
            "".join(cell.get("source", [])) for cell in cells if isinstance(cell, dict)
        )
        out.append((path, source))
    return out


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def check_em_dashes() -> list[str]:
    findings: list[str] = []
    for path in iter_text_files():
        if EM_DASH in path.read_text(encoding="utf-8"):
            findings.append(f"em dash in {_rel(path)} (use a colon, comma, or hyphen)")
    for path, source in iter_notebook_sources():
        if EM_DASH in source:
            findings.append(f"em dash in {_rel(path)} (a notebook source cell)")
    return findings


def check_pip() -> list[str]:
    findings: list[str] = []
    for path in iter_text_files():
        if PIP_INSTALL.search(path.read_text(encoding="utf-8")):
            findings.append(f"'pip install' in {_rel(path)} (use uv)")
    for path, source in iter_notebook_sources():
        if PIP_INSTALL.search(source):
            findings.append(f"'pip install' in {_rel(path)} (use uv)")
    return findings


def check_notebook_numbering() -> list[str]:
    paths = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    if not paths:
        return []
    findings: list[str] = []
    numbers: list[int] = []
    pattern = re.compile(r"^(0[1-6])_.+\.ipynb$")
    for path in paths:
        match = pattern.match(path.name)
        if match is None:
            findings.append(f"notebook {path.name} is not named 0N_... with N in 1..6")
        else:
            numbers.append(int(match.group(1)))
    expected = list(range(1, len(numbers) + 1))
    if sorted(numbers) != expected:
        findings.append(f"notebook numbers {sorted(numbers)} are not a gap-free 01.. sequence")
    return findings


def _check_config_file(path: Path) -> list[str]:
    import yaml

    findings: list[str] = []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return findings
    if not isinstance(data, dict):
        return findings
    key = data.get("embedding_api_key")
    if isinstance(key, str) and key.strip():
        findings.append(f"embedding_api_key is set in {_rel(path)} (must be empty: local-only)")
    model = data.get("embedding_model")
    if isinstance(model, str) and model.startswith(REMOTE_PREFIXES):
        findings.append(f"remote embedding_model '{model}' in {_rel(path)} (use a local model)")
    embedding = data.get("embedding")
    if isinstance(embedding, dict) and embedding.get("local_only") is False:
        findings.append(f"embedding.local_only is false in {_rel(path)}")
    return findings


def check_embeddings_local_only() -> list[str]:
    findings: list[str] = []
    configs = list((REPO_ROOT / "config").glob("*.yaml"))
    configs += list(REPO_ROOT.glob("slopo.conf.yaml"))
    for path in configs:
        findings.extend(_check_config_file(path))
    for path in iter_text_files():
        if path.suffix != ".py":
            continue
        text = path.read_text(encoding="utf-8")
        if REMOTE_IMPORT.search(text):
            findings.append(f"remote embedding/provider import in {_rel(path)} (local-only)")
        if REMOTE_KEY.search(text):
            findings.append(f"an embedding API key is assigned in {_rel(path)} (local-only)")
    return findings


CHECKS = {
    "no em dashes": check_em_dashes,
    "uv not pip": check_pip,
    "notebooks 01-06": check_notebook_numbering,
    "embeddings-local-only": check_embeddings_local_only,
}


def main() -> int:
    total = 0
    for label, check in CHECKS.items():
        findings = check()
        if findings:
            total += len(findings)
            print(f"FAIL  {label}:")
            for finding in findings:
                print(f"      - {finding}")
        else:
            print(f"ok    {label}")
    if total:
        print(f"\n{total} convention finding(s).")
        return 1
    print("\nAll convention checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
