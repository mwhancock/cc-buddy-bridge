"""Daemon settings from ``~/.config/cc-buddy-bridge/config.toml``.

A file (not only CLI flags) because the installed service runs a plain
``cc-buddy-bridge daemon``. Command-line flags override it::

    [openrouter_proxy]
    enabled = true
    port = 11435
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

DEFAULT_OPENROUTER_PORT = 11435


@dataclass(frozen=True)
class OpenRouterProxyConfig:
    enabled: bool = False
    port: int = DEFAULT_OPENROUTER_PORT


def default_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "cc-buddy-bridge" / "config.toml"


def valid_port(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v < 65536


def load_openrouter_config(path: Optional[Path] = None) -> OpenRouterProxyConfig:
    """Defaults (proxy off) if the file is missing or bad; never raises."""
    target = path if path is not None else default_path()
    try:
        with target.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return OpenRouterProxyConfig()
    except (OSError, ValueError) as e:
        log.warning("config: failed to read %s (%s); using defaults", target, e)
        return OpenRouterProxyConfig()
    section = data.get("openrouter_proxy")
    if not isinstance(section, dict):
        return OpenRouterProxyConfig()
    enabled = section.get("enabled", False)
    if not isinstance(enabled, bool):
        log.warning("config: openrouter_proxy.enabled must be true or false; treating as false")
        enabled = False
    port = section.get("port", DEFAULT_OPENROUTER_PORT)
    if not valid_port(port):
        log.warning("config: invalid openrouter_proxy.port %r; using %d", port, DEFAULT_OPENROUTER_PORT)
        port = DEFAULT_OPENROUTER_PORT
    return OpenRouterProxyConfig(enabled=enabled, port=port)
