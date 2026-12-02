"""Supported local application entry point with enforced loopback binding."""

from __future__ import annotations

import argparse
import ipaddress
import sys
from collections.abc import Sequence

import uvicorn

from cortexroute.config import (
    ConfigurationError,
    ConfigurationIssue,
    Settings,
    get_settings,
)
from cortexroute.config.settings import LOOPBACK_HOSTS


def resolve_bind(settings: Settings) -> tuple[str, int]:
    """Return the only supported bind address, rejecting non-loopback hosts."""

    host = settings.api_host
    if host not in LOOPBACK_HOSTS:
        try:
            parsed = ipaddress.ip_address(host)
        except ValueError:
            parsed = None
        if parsed is None or not parsed.is_loopback:
            raise ConfigurationError((ConfigurationIssue("api_host", "non_loopback_binding"),))
    return host, settings.api_port


def main(argv: Sequence[str] | None = None) -> None:
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] == "route":
        from cortexroute.routing.demo import main as demo_main

        raise SystemExit(demo_main(raw[1:]))

    parser = argparse.ArgumentParser(prog="cortexroute")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate settings and print the bind address without starting a server.",
    )
    args = parser.parse_args(raw)

    settings = get_settings()
    host, port = resolve_bind(settings)
    if args.check:
        print(f"{host}:{port}")
        return

    uvicorn.run(
        "cortexroute.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
