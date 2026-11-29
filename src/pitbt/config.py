"""Paths, configuration loading and the SEC user agent."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded source files (git-ignored)
PROCESSED = DATA / "processed"  # compact parquet files used by the backtest
RESULTS = ROOT / "results"
CONFIG_FILE = ROOT / "config" / "strategy.yaml"


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _read_dotenv() -> dict[str, str]:
    env_file = ROOT / ".env"
    out: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def sec_user_agent() -> str:
    """SEC fair-access policy requires a contact in the User-Agent ("Name email").

    Set it via the environment variable SEC_USER_AGENT or a git-ignored `.env` file.
    """
    ua = os.environ.get("SEC_USER_AGENT") or _read_dotenv().get("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError(
            "Set SEC_USER_AGENT (e.g. 'Jane Doe jane@example.com') in your environment "
            "or in a .env file in the project root. See README > Reproduce."
        )
    return ua
