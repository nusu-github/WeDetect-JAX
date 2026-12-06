"""Shared pytest configuration and fixtures for upstream PyTorch parity tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_UPSTREAM_DIR = REPO_ROOT.parent / "WeDetect"
WEIGHTS_DIR = REPO_ROOT / "weights"


def get_upstream_root() -> Path:
    """Return the path to the upstream ``WeChatCV/WeDetect`` checkout."""
    env_override = os.environ.get("WEDETECT_UPSTREAM_DIR")
    return Path(env_override) if env_override else DEFAULT_UPSTREAM_DIR


@pytest.fixture(scope="session")
def upstream_root() -> Path:
    """Return the upstream ``WeChatCV/WeDetect`` directory, skipping if absent."""
    root = get_upstream_root()
    if not root.is_dir():
        pytest.skip(f"Upstream WeDetect reference checkout not found at {root}")
    return root


@pytest.fixture(scope="session")
def weights_dir() -> Path:
    """Return the gitignored repository ``weights/`` directory for cached checkpoints."""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return WEIGHTS_DIR
