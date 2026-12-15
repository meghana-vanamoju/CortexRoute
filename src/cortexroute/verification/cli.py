"""Operator-invoked controlled verification CLI.

This CLI never runs automatically on import or application startup. Phase 1
supports simulation, dry-run, and authorization validation only; it does not
execute real inference or contact cloud providers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from cortexroute.config.settings import Settings
from cortexroute.domain import EvidenceSource, PolicyRejectionError, ProviderName
from cortexroute.providers.gemini import GeminiProvider
from cortexroute.providers.groq import GroqProvider
from cortexroute.providers.ollama import OllamaProvider
from cortexroute.providers.openrouter import (
    GOOGLE_AI_STUDIO_PROVIDER_NAME,
    GOOGLE_AI_STUDIO_PROVIDER_SLUG,
    OpenRouterProvider,
)
from cortexroute.registry import load_model_registry, load_pricing_snapshot
from cortexroute.verification import (
    VerificationMode,
    VerificationPolicy,
    VerificationRunner,
)
from cortexroute.verification.policy import (
    ALLOWED_LOCAL_MODELS,
    ResourcePolicy,
)
from cortexroute.verification.records import VerificationRecord
from cortexroute.verification.runner import LinuxProcResourceMonitor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cortexroute.verification.cli",
        description="Controlled, invocation-scoped provider verification.",
    )
    parser.add_argument(
        "--mode", choices=("simulation", "dry-run", "local", "cloud"), default="simulation"
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate without executing.")
    parser.add_argument("--provider", default="ollama", help="Provider to verify.")
    parser.add_argument("--model", default="ollama/llama3.2:latest", help="Registry model key.")
    parser.add_argument(
        "--local-authorized", action="store_true", help="Authorize this invocation only."
    )
    parser.add_argument(
        "--cloud-authorized", action="store_true", help="Authorize this cloud invocation only."
    )
    parser.add_argument(
        "--resource-policy",
        choices=("llama3.2", "qwen3", "qwen25-05b", "llama32-1b", "qwen25-15b"),
    )
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--max-context-tokens", type=int)
    parser.add_argument("--min-available-ram-mib", type=int)
    parser.add_argument("--max-swap-growth-mib", type=int)
    parser.add_argument("--max-authorized-cost-usd", type=Decimal)
    parser.add_argument(
        "--pricing-snapshot",
        type=Path,
        default=None,
        help="Trusted versioned pricing snapshot (packaged default if omitted).",
    )
    parser.add_argument("--max-input-characters", type=int)
    parser.add_argument("--prompt-id", choices=("exact-ok",), default="exact-ok")
    parser.add_argument("--record-output", type=Path)
    return parser


def _resource_policy(args: argparse.Namespace) -> ResourcePolicy | None:
    if args.mode == "cloud" or args.model not in ALLOWED_LOCAL_MODELS:
        # Cloud (and unknown) models carry no local resource policy.
        return None
    model_key = args.model
    if args.resource_policy == "qwen3" or model_key == "ollama/qwen3:8b":
        factory = ResourcePolicy.for_qwen3
    elif args.resource_policy == "qwen25-05b" or model_key == "ollama/qwen2.5:0.5b":
        factory = ResourcePolicy.for_qwen25_05b
    elif args.resource_policy == "llama32-1b" or model_key == "ollama/llama3.2:1b":
        factory = ResourcePolicy.for_llama32_1b
    elif args.resource_policy == "qwen25-15b" or model_key == "ollama/qwen2.5:1.5b":
        factory = ResourcePolicy.for_qwen25_15b
    else:
        factory = ResourcePolicy.for_llama3_2

    kwargs: dict[str, Any] = {}
    if args.timeout_seconds is not None:
        kwargs["timeout_seconds"] = args.timeout_seconds
    if args.max_output_tokens is not None:
        kwargs["output_limit"] = args.max_output_tokens
    if args.max_context_tokens is not None:
        kwargs["context_limit"] = args.max_context_tokens
    if args.min_available_ram_mib is not None:
        kwargs["min_available_ram_bytes"] = args.min_available_ram_mib * 1024**2
    if args.max_swap_growth_mib is not None:
        kwargs["max_swap_growth_bytes"] = args.max_swap_growth_mib * 1024**2
    return factory(**kwargs)


def _policy_from_args(args: argparse.Namespace, settings: Any = None) -> VerificationPolicy:
    if settings is None:
        settings = Settings()
    if args.dry_run or args.mode == "dry-run":
        mode = VerificationMode.DRY_RUN
    elif args.mode == "cloud":
        mode = VerificationMode.CLOUD
    else:
        mode = VerificationMode(args.mode)
    if args.cloud_authorized and mode is not VerificationMode.CLOUD:
        raise PolicyRejectionError.single("cloud_authorization", "not_applicable")
    resource_policy = _resource_policy(args)

    verified_input_price: Decimal | None = None
    verified_output_price: Decimal | None = None
    pricing_source_url: str | None = None
    pricing_verified_at: datetime | None = None
    if mode is VerificationMode.CLOUD:
        # Pricing must come from the trusted versioned snapshot, never from
        # CLI arguments (arbitrary prices are not permitted).
        snapshot = load_pricing_snapshot(args.pricing_snapshot)
        entry = snapshot.get(args.provider, args.model)
        if entry is None or not snapshot.is_usable(entry):
            raise PolicyRejectionError.single("pricing", "unverified")
        verified_input_price = entry.input_price_per_1m_usd
        verified_output_price = entry.output_price_per_1m_usd
        pricing_source_url = entry.source_url
        pricing_verified_at = datetime.combine(entry.verified_at, datetime.min.time(), tzinfo=UTC)

    return VerificationPolicy(
        mode=mode,
        provider=ProviderName(args.provider),
        model_key=args.model,
        resource_policy=resource_policy,
        local_authorized=args.local_authorized,
        cloud_authorized=args.cloud_authorized,
        cloud_credential_available=(
            settings.openrouter_api_key is not None
            if args.provider == "openrouter"
            else settings.gemini_api_key is not None
            if args.provider == "gemini"
            else settings.groq_api_key is not None
        ),
        dry_run=args.dry_run or mode is VerificationMode.DRY_RUN,
        synthetic_prompt_id=args.prompt_id,
        timeout_seconds=args.timeout_seconds if args.timeout_seconds is not None else 30.0,
        max_output_tokens=args.max_output_tokens if args.max_output_tokens is not None else 64,
        max_input_characters=args.max_input_characters
        if args.max_input_characters is not None
        else 512,
        max_authorized_cost_usd=args.max_authorized_cost_usd
        if args.max_authorized_cost_usd is not None
        else Decimal("0"),
        verified_input_price_per_1m_usd=verified_input_price,
        verified_output_price_per_1m_usd=verified_output_price,
        pricing_source_url=pricing_source_url,
        pricing_verified_at=pricing_verified_at,
    )


def _execution_evidence_source(client: Any | None) -> EvidenceSource:
    """Return the evidence source implied by the CLI execution wiring.

    An injected HTTPX client is the offline test seam. It must never be
    described as provider-reported, even when it exercises the exact
    production adapter-construction path.
    """

    if client is not None:
        return EvidenceSource.MOCK_VERIFIED
    return EvidenceSource.PROVIDER_REPORTED


def _write_record(path: Path, record: VerificationRecord) -> None:
    if path.exists():
        raise FileExistsError(f"record already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record.model_dump(mode="json"), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _print_summary(record: VerificationRecord, invoked: bool = False) -> None:
    print(f"verification_status={record.execution_status}")
    print(f"provider={record.requested_provider.value}")
    print(f"model={record.requested_model_key}")
    print(f"authorization={record.execution_authorization}")
    print(f"request_count={record.request_count}")
    print(f"adapter_invoked={record.adapter_invoked}")
    print(f"invoked={invoked}")
    print(f"http_request_dispatched={record.http_request_dispatched}")
    print(f"response_received={record.response_received}")
    print(f"successful_inference={record.successful_inference}")
    print(f"diagnostic_reason={record.diagnostic_reason or 'none'}")
    print(f"failure_code={record.failure_code.value if record.failure_code else 'none'}")
    print(f"usage_input={record.usage.input_tokens}")
    print(f"usage_output={record.usage.output_tokens}")
    print(f"usage_total={record.usage.total_tokens}")
    print(f"latency_ms={record.end_to_end_latency_ms}")
    print(f"evidence={record.evidence_classification.value}")


async def _run(args: argparse.Namespace, *, client: Any = None) -> int:
    settings = Settings()
    execution_evidence_source = _execution_evidence_source(client)
    try:
        policy = _policy_from_args(args, settings)
    except Exception as exc:  # noqa: BLE001 - CLI failures are sanitized
        print(f"verification_error={type(exc).__name__}")
        return 1

    registry = load_model_registry()
    adapter_builder = None
    model_inspector = None
    if policy.executes:
        try:
            model = registry.get_model(policy.model_key)
            if policy.mode is VerificationMode.LOCAL:
                provider_spec = registry.get_provider(ProviderName.OLLAMA)
                provider: Any = OllamaProvider(
                    model,
                    timeout_seconds=policy.effective_timeout_seconds,
                    provider_spec=provider_spec,
                    client=client,
                    evidence_source=execution_evidence_source,
                )

                def adapter_builder(selected_model: Any) -> Any:
                    return provider

                def model_inspector(selected_model: Any) -> Any:
                    return provider.inspect_model()
            elif policy.mode is VerificationMode.CLOUD:
                if model.provider is ProviderName.GROQ:
                    if settings.groq_api_key is None:
                        raise PolicyRejectionError.single("cloud_credential", "required")
                    provider_spec = registry.get_provider(ProviderName.GROQ)
                    provider = GroqProvider(
                        model,
                        settings.groq_api_key,
                        timeout_seconds=policy.effective_timeout_seconds,
                        provider_spec=provider_spec,
                        client=client,
                        evidence_source=execution_evidence_source,
                    )
                elif model.provider is ProviderName.GEMINI:
                    if settings.gemini_api_key is None:
                        raise PolicyRejectionError.single("cloud_credential", "required")
                    provider_spec = registry.get_provider(ProviderName.GEMINI)
                    provider = GeminiProvider(
                        model,
                        settings.gemini_api_key,
                        timeout_seconds=policy.effective_timeout_seconds,
                        provider_spec=provider_spec,
                        client=client,
                        evidence_source=execution_evidence_source,
                    )
                elif model.provider is ProviderName.OPENROUTER:
                    if settings.openrouter_api_key is None:
                        raise PolicyRejectionError.single("cloud_credential", "required")
                    provider_spec = registry.get_provider(ProviderName.OPENROUTER)
                    provider = OpenRouterProvider(
                        model,
                        settings.openrouter_api_key,
                        timeout_seconds=policy.effective_timeout_seconds,
                        provider_spec=provider_spec,
                        client=client,
                        pinned_provider=GOOGLE_AI_STUDIO_PROVIDER_SLUG,
                        expected_provider_name=GOOGLE_AI_STUDIO_PROVIDER_NAME,
                        evidence_source=execution_evidence_source,
                    )
                else:
                    raise PolicyRejectionError.single("provider", "not_allowlisted")

                def adapter_builder(selected_model: Any) -> Any:
                    return provider
        except Exception as exc:  # noqa: BLE001 - CLI failures are sanitized
            print(f"verification_error={type(exc).__name__}")
            return 1

    runner = VerificationRunner(
        registry,
        adapter_builder=adapter_builder,
        model_inspector=model_inspector,
        resource_monitor_factory=lambda resource_policy: LinuxProcResourceMonitor(resource_policy),
        git_info=_git_info,
    )
    try:
        outcome = await runner.run(policy)
    except Exception as exc:  # noqa: BLE001 - CLI failures are sanitized
        print(f"verification_error={type(exc).__name__}")
        return 1

    _print_summary(outcome.record, outcome.invoked)
    if args.record_output is not None:
        try:
            _write_record(args.record_output, outcome.record)
        except (OSError, ValueError) as exc:
            print(f"record_write_error={type(exc).__name__}")
            return 1
    return 0 if outcome.record.execution_status in {"success", "dry_run", "not_executed"} else 1


def _git_info() -> tuple[str | None, bool | None]:
    import subprocess

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return commit or None, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def main(argv: list[str] | None = None, *, client: Any = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run(args, client=client))


if __name__ == "__main__":
    raise SystemExit(main())
