"""Synthetic config bundles for the C1 tests; no house data and no real secrets."""

from __future__ import annotations

import shutil
from pathlib import Path

from vva_app.config import StartupConfig, load_startup_config

CONFIGS_ROOT = Path(__file__).resolve().parents[1] / "configs"
SITE_EXAMPLE = CONFIGS_ROOT / "site.example"

REQUIRED_SECRETS = (
    "VVA_API_TOKEN",
    "VVA_CAM_FRONT_SUB_URL",
    "VVA_CAM_FRONT_MAIN_URL",
    "VVA_NOTIFY_WEBHOOK_URL",
    "VVA_TELEGRAM_BOT_TOKEN",
    "VVA_TELEGRAM_CHAT_ID",
    "VVA_DMS_PING_URL",
)


def copy_defaults(tmp_path: Path) -> Path:
    """Copy the repository defaults into a disposable directory."""
    destination = tmp_path / "configs"
    shutil.copytree(CONFIGS_ROOT, destination)
    return destination


def copy_site(tmp_path: Path) -> Path:
    """Copy the synthetic example bundle into a disposable directory."""
    destination = tmp_path / "site"
    shutil.copytree(SITE_EXAMPLE, destination)
    return destination


def set_fake_secrets(monkeypatch) -> None:
    """Set every secret NAME the example configuration requires to a fake value."""
    for name in REQUIRED_SECRETS:
        monkeypatch.setenv(name, "fake-value")


def load_example(tmp_path: Path, monkeypatch) -> StartupConfig:
    """Load a disposable copy of the shipped example bundle."""
    set_fake_secrets(monkeypatch)
    return load_startup_config(site_dir=copy_site(tmp_path), configs_dir=copy_defaults(tmp_path))


def replace_in_file(path: Path, old: str, new: str) -> None:
    """Replace one exact fragment, failing loudly when the fixture drifts."""
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise AssertionError(f"{old!r} not found in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")
