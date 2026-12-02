# ruff: noqa: E501
"""CortexRoute Streamlit observability dashboard."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from cortexroute.dashboard.api_client import ApiClient
from cortexroute.dashboard.design import (
    THEMES,
    empty_state,
    evidence_label,
    flow_diagram,
    metric_card,
    page_header,
    provider_card,
    render_chart,
    routing_explanation,
    section_header,
    status_pill,
    theme_css,
)

st.set_page_config(
    page_title="CortexRoute · AI Routing Intelligence",
    page_icon=":material/alt_route:",
    layout="wide",
    initial_sidebar_state="auto",
)

if "api_base" not in st.session_state:
    st.session_state.api_base = "http://127.0.0.1:8000"
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"
if "theme" not in st.session_state:
    requested_theme = st.query_params.get("theme", "dark")
    st.session_state.theme = requested_theme if requested_theme in THEMES else "dark"
if "light_theme_toggle" not in st.session_state:
    st.session_state.light_theme_toggle = st.session_state.theme == "light"

THEME: str = st.session_state.theme


def client() -> ApiClient:
    return ApiClient(base_url=st.session_state.api_base)


def safe_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    try:
        return fn(*args, **kwargs), None
    except requests.RequestException as exc:
        return None, str(exc)


def load_saved_ml_comparison() -> tuple[dict[str, Any] | None, str | None]:
    artifact_path = (
        Path(__file__).resolve().parents[3] / "docs/experiments/stage-12-15-results.json"
    )
    try:
        document = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)
    experiments = document.get("experiments", [])
    for experiment in experiments:
        if experiment.get("name") == "ML development evaluation":
            return experiment, None
    return None, "ML development evaluation was not found in the saved experiment artifact."


def value_number(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def format_count(value: Any) -> str:
    number = value_number(value)
    return f"{int(number):,}" if number is not None else "Unavailable"


def format_latency(value: Any) -> str:
    number = value_number(value)
    return f"{number:.1f} ms" if number is not None else "Unavailable"


def format_cost(value: Any) -> str:
    number = value_number(value)
    if number is None:
        return "Unavailable"
    precision = 9 if 0 < abs(number) < 0.000001 else 6
    return f"${number:,.{precision}f}"


def humanize_identifier(value: Any) -> str:
    acronyms = {
        "ai": "AI",
        "api": "API",
        "f1": "F1",
        "id": "ID",
        "json": "JSON",
        "ml": "ML",
        "utc": "UTC",
    }
    words = str(value).replace("-", "_").split("_")
    return " ".join(acronyms.get(word.lower(), word.capitalize()) for word in words)


def short_model_name(value: Any) -> str:
    model_key = str(value)
    provider, separator, identifier = model_key.partition("/")
    name = identifier.rsplit("/", 1)[-1] if separator else model_key
    available = 22 - len(provider) - 3 if separator else 22
    if len(name) > available:
        name = f"{name[: max(1, available - 1)]}…"
    return f"{provider} · {name}" if separator else name


def render_confusion_matrix(
    matrix: list[list[int]],
    labels: list[str],
    *,
    key: str,
    height: int,
) -> None:
    display_labels = [
        short_model_name(label) if "/" in label else humanize_identifier(label) for label in labels
    ]
    colors = THEMES[THEME]
    color_stops = [colors["table_row"], colors["accent"], colors["chart_10"]]

    def interpolate(start: str, end: str, amount: float) -> str:
        start_rgb = tuple(int(start[index : index + 2], 16) for index in (1, 3, 5))
        end_rgb = tuple(int(end[index : index + 2], 16) for index in (1, 3, 5))
        rgb = tuple(
            round(left + (right - left) * amount)
            for left, right in zip(start_rgb, end_rgb, strict=True)
        )
        return "#" + "".join(f"{channel:02X}" for channel in rgb)

    def luminance(color: str) -> float:
        channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [
            channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
            for channel in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def contrast(foreground: str, background: str) -> float:
        lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
        return (lighter + 0.05) / (darker + 0.05)

    matrix_min = min(min(row) for row in matrix)
    matrix_max = max(max(row) for row in matrix)
    annotations: list[dict[str, Any]] = []
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            position = (
                (value - matrix_min) / (matrix_max - matrix_min)
                if matrix_max != matrix_min
                else 0.5
            )
            if position <= 0.5:
                cell_color = interpolate(color_stops[0], color_stops[1], position * 2)
            else:
                cell_color = interpolate(color_stops[1], color_stops[2], (position - 0.5) * 2)
            foreground = max(
                (colors["text"], colors["accent_text"]),
                key=lambda candidate: contrast(candidate, cell_color),
            )
            annotations.append(
                {
                    "x": display_labels[column_index],
                    "y": display_labels[row_index],
                    "text": str(value),
                    "showarrow": False,
                    "font": {"color": foreground, "size": 12},
                }
            )
    figure = px.imshow(
        matrix,
        x=display_labels,
        y=display_labels,
        labels={"x": "Predicted class", "y": "Actual class", "color": "Count"},
        color_continuous_scale=color_stops,
    )
    figure.update_layout(annotations=annotations)
    figure.update_xaxes(tickangle=-30, automargin=True)
    figure.update_yaxes(automargin=True)
    render_chart(
        figure,
        THEME,
        height,
        key,
        margin={"l": 112, "r": 18, "t": 30, "b": 96},
    )
    full_labels = " · ".join(
        f"{display}: {original}"
        for display, original in zip(display_labels, labels, strict=True)
        if display != original
    )
    if full_labels:
        st.caption(f"Full class identifiers: {full_labels}")


def format_table_timestamps(frame: pd.DataFrame) -> pd.DataFrame:
    formatted = frame.copy()
    timestamp_columns = {"created_at_utc", "timestamp_utc", "created_at", "timestamp"}
    for column in timestamp_columns.intersection(formatted.columns):
        source = formatted[column]
        parsed = pd.to_datetime(source, utc=True, errors="coerce")
        rendered = parsed.dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        formatted[column] = rendered.where(parsed.notna(), source)
    return formatted


def display_frame(frame: pd.DataFrame, *, height: int | None = None) -> None:
    colors = THEMES[THEME]
    frame = format_table_timestamps(frame)
    styled_frame = (
        frame.style.set_properties(
            **{
                "background-color": colors["table_row"],
                "color": colors["text"],
                "border-color": colors["border"],
            }
        )
        .map_index(
            lambda _: (
                f"color: {colors['text']}; background-color: {colors['table_header']}; "
                f"border-color: {colors['border']}; font-weight: 600;"
            ),
            axis="columns",
        )
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [
                        ("background-color", colors["table_header"]),
                        ("color", colors["text"]),
                        ("border-color", colors["border"]),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", colors["table_row"]),
                        ("color", colors["text"]),
                        ("border-color", colors["border"]),
                    ],
                },
                {
                    "selector": "tbody tr:nth-child(even) td",
                    "props": [("background-color", colors["table_alt"])],
                },
            ],
            overwrite=False,
        )
    )
    percentage_columns = {
        "success_rate",
        "value",
        "accuracy",
        "precision",
        "precision_macro",
        "recall",
        "recall_macro",
        "f1",
        "f1_macro",
    }
    labels = {
        "created_at_utc": "Timestamp (UTC)",
        "timestamp_utc": "Timestamp (UTC)",
        "created_at": "Created (UTC)",
        "timestamp": "Timestamp (UTC)",
        "request_id": "Request ID",
        "selected_model": "Model",
        "model_key": "Model key",
        "provider_model_id": "Provider model ID",
        "routing_strategy": "Strategy",
        "strategy": "Strategy",
        "estimated_cost_usd": "Est. cost (USD)",
        "avg_estimated_cost_usd": "Avg. est. cost (USD)",
        "avg_latency_ms": "Avg. latency (ms)",
        "fallback_count": "Fallbacks",
        "context_window_tokens": "Context window",
        "historical_verification": "Historical verification",
        "evidence_source": "Evidence source",
        "evidence_mode": "Evidence mode",
    }
    number_columns: dict[str, tuple[str, str, Literal["small", "medium"]]] = {
        "latency_ms": ("Latency (ms)", "%.2f", "small"),
        "estimated_cost_usd": ("Est. cost (USD)", "$%.9f", "medium"),
        "avg_estimated_cost_usd": ("Avg. est. cost (USD)", "$%.9f", "medium"),
        "avg_latency_ms": ("Avg. latency (ms)", "%.2f", "small"),
    }
    column_config: dict[str, Any] = {}
    for column in frame.columns:
        column_name = str(column)
        if column_name in percentage_columns:
            column_config[column_name] = st.column_config.NumberColumn(
                labels.get(column_name, humanize_identifier(column_name)),
                format="percent",
                width="small",
            )
        elif column_name in number_columns:
            label, number_format, width = number_columns[column_name]
            column_config[column_name] = st.column_config.NumberColumn(
                label,
                format=number_format,
                width=width,
            )
        else:
            if column_name in {"created_at_utc", "timestamp_utc", "created_at", "timestamp"}:
                column_config[column_name] = st.column_config.TextColumn(
                    labels.get(column_name, humanize_identifier(column_name)),
                    width="large",
                )
            elif column_name in {
                "request_id",
                "selected_model",
                "model_key",
                "provider_model_id",
                "excluded_reasons",
            }:
                column_config[column_name] = st.column_config.TextColumn(
                    labels.get(column_name, humanize_identifier(column_name)),
                    width="large",
                )
            else:
                column_config[column_name] = labels.get(
                    column_name,
                    humanize_identifier(column_name),
                )
    arguments: dict[str, Any] = {
        "width": "stretch",
        "hide_index": True,
        "column_config": column_config,
    }
    if height is not None:
        arguments["height"] = height
    st.dataframe(styled_frame, **arguments)


def show_backend_error(message: str) -> None:
    st.error(f"Backend request failed: {message}")


def execution_timeline(attempts: list[dict[str, Any]], fallbacks: list[dict[str, Any]]) -> None:
    rows = []
    for attempt in attempts:
        rows.append(
            {
                "event": f"Attempt {attempt.get('attempt', '—')}",
                "model": attempt.get("model_key", "—"),
                "status": attempt.get("status", "—"),
                "latency_ms": attempt.get("latency_ms"),
                "evidence": attempt.get("evidence_source", "—"),
            }
        )
    for fallback in fallbacks:
        rows.append(
            {
                "event": "Fallback",
                "model": fallback.get("to_model", fallback.get("model_key", "—")),
                "status": fallback.get("reason", fallback.get("status", "—")),
                "latency_ms": fallback.get("latency_ms"),
                "evidence": fallback.get("evidence_source", "—"),
            }
        )
    if rows:
        display_frame(pd.DataFrame(rows))
    else:
        empty_state("No retry or fallback events were recorded for this execution.")


api = client()
health, health_error = safe_call(api.health)

with st.sidebar:
    st.markdown(
        """
        <div class="cr-brand">
          <div class="cr-logo" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                 stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="5" cy="12" r="2.1"></circle>
              <circle cx="19" cy="6" r="2.1"></circle>
              <circle cx="19" cy="18" r="2.1"></circle>
              <path d="M7.1 11.2 16.8 6.8M7.1 12.8l9.7 4.4"></path>
            </svg>
          </div>
          <div>
            <div class="cr-brand-name">CortexRoute</div>
            <div class="cr-brand-subtitle">AI ROUTING INTELLIGENCE</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("NAVIGATION")
    navigation = [
        (
            "OBSERVE",
            [
                ("Overview", ":material/dashboard:"),
                ("Analytics", ":material/monitoring:"),
                ("Request History", ":material/receipt_long:"),
            ],
        ),
        (
            "ROUTE",
            [
                ("AI Playground", ":material/science:"),
                ("Routing Inspector", ":material/account_tree:"),
            ],
        ),
        (
            "MANAGE",
            [("Model Registry", ":material/storage:"), ("Benchmark Lab", ":material/experiment:")],
        ),
    ]
    for group, entries in navigation:
        st.caption(group)
        for label, icon in entries:
            if st.button(
                label,
                icon=icon,
                key=f"navigate_{label}",
                type="primary" if st.session_state.active_page == label else "secondary",
                width="stretch",
            ):
                st.session_state.active_page = label

    st.markdown("---")
    st.caption("SETTINGS")
    st.session_state.api_base = st.text_input("Backend endpoint", st.session_state.api_base)
    if st.session_state.api_base != api.base_url:
        api = client()
        health, health_error = safe_call(api.health)
    theme_light = st.toggle("Light theme", key="light_theme_toggle")
    st.session_state.theme = "light" if theme_light else "dark"
    THEME = st.session_state.theme
    st.query_params["theme"] = THEME
    st.markdown(theme_css(THEME), unsafe_allow_html=True)

    st.markdown("---")
    if health_error or not health:
        st.markdown(status_pill("Backend unavailable", "danger"), unsafe_allow_html=True)
        st.caption("Check the backend endpoint above.")
    else:
        st.markdown(status_pill("Backend connected", "success"), unsafe_allow_html=True)
        st.caption(f"{health.get('service', 'service')} · v{health.get('version', 'unknown')}")
    st.markdown(status_pill("Simulation mode", "warning"), unsafe_allow_html=True)
    st.caption("General provider inference is not enabled.")

page = st.session_state.active_page


def page_overview() -> None:
    page_header(
        "Overview",
        "Live view of routing activity, execution health, and model selection.",
        "OBSERVABILITY / OVERVIEW",
    )
    summary, summary_error = safe_call(api.analytics_summary)
    models, models_error = safe_call(api.analytics_models)
    registry, registry_error = safe_call(api.models)

    if summary_error:
        show_backend_error(summary_error)
        summary = {}
    summary = summary or {}
    recent = summary.get("recent_activity", [])
    recent_df = pd.DataFrame(recent)
    total = summary.get("total_requests")
    successful = summary.get("successful_requests")
    success_rate = value_number(summary.get("success_rate"))
    total_tokens: int | None = None
    fallback_rate: float | None = None
    if recent:
        token_rows = [
            (value_number(row.get("input_tokens")), value_number(row.get("output_tokens")))
            for row in recent
        ]
        if all(
            input_tokens is not None and output_tokens is not None
            for input_tokens, output_tokens in token_rows
        ):
            total_tokens = int(
                sum(
                    input_tokens + output_tokens
                    for input_tokens, output_tokens in token_rows
                    if input_tokens is not None and output_tokens is not None
                )
            )
        fallback_rate = sum(1 for row in recent if int(row.get("fallback_count") or 0) > 0) / len(
            recent
        )

    metrics = [
        (
            "Total requests",
            format_count(total),
            f"{format_count(successful)} successful" if total is not None else None,
        ),
        (
            "Average latency",
            format_latency(summary.get("average_latency_ms")),
            "Across recorded executions",
        ),
        (
            "Success rate",
            f"{success_rate:.1%}" if success_rate is not None else "Unavailable",
            "Across recorded executions",
        ),
        (
            "Estimated cost",
            format_cost(summary.get("estimated_cost_usd")),
            "Simulation estimate · all recorded requests",
        ),
        (
            "Token usage",
            format_count(total_tokens),
            f"Sum of {len(recent)} latest request records"
            if total_tokens is not None
            else "Unavailable in recent records",
        ),
        (
            "Fallback rate",
            f"{fallback_rate:.1%}" if fallback_rate is not None else "Unavailable",
            f"Among {len(recent)} latest request records"
            if fallback_rate is not None
            else "No recent records",
        ),
    ]
    for start in range(0, len(metrics), 3):
        cols = st.columns(3)
        for column, (label, value, detail) in zip(cols, metrics[start : start + 3], strict=True):
            with column:
                metric_card(label, value, detail)

    st.write("")
    section_header(
        "Provider performance", "Aggregated from persisted request records · simulated execution"
    )
    if models_error:
        show_backend_error(models_error)
    else:
        provider_by_model = {
            entry.get("model_key"): entry.get("provider")
            for entry in (registry or {}).get("models", [])
        }
        provider_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"total": 0.0, "successful": 0.0, "latency": 0.0, "fallbacks": 0.0}
        )
        for item in (models or {}).get("items", []):
            model_name = str(item.get("model", "unknown"))
            provider = provider_by_model.get(model_name, model_name.split("/", 1)[0])
            bucket = provider_stats[str(provider)]
            bucket["total"] += float(item.get("total") or 0)
            bucket["successful"] += float(item.get("successful") or 0)
            bucket["latency"] += float(item.get("avg_latency_ms") or 0) * float(
                item.get("total") or 0
            )
            bucket["fallbacks"] += float(item.get("fallback_count") or 0)
        if provider_stats:
            sorted_providers = sorted(provider_stats.items())
            for start in range(0, len(sorted_providers), 4):
                columns = st.columns(min(len(sorted_providers) - start, 4))
                for column, (name, stats) in zip(
                    columns, sorted_providers[start : start + 4], strict=True
                ):
                    with column:
                        total_count = int(stats["total"])
                        avg_latency = stats["latency"] / stats["total"] if stats["total"] else 0
                        provider_card(
                            name,
                            f"{total_count:,} requests",
                            f"{stats['successful']:.0f} successful · {avg_latency:.2f} ms avg · {stats['fallbacks']:.0f} fallbacks",
                        )
        else:
            empty_state("Provider performance is unavailable until request records exist.")
    if registry_error:
        st.caption(f"Provider labels could not be resolved from the registry: {registry_error}")

    st.write("")
    col_models, col_strategies = st.columns([1.05, 0.95])
    with col_models:
        section_header("Model selection", "Recorded selections")
        model_data = pd.DataFrame(summary.get("model_usage", []))
        if not model_data.empty:
            model_data["display_name"] = model_data["key"].map(short_model_name)
            figure = px.pie(
                model_data,
                names="display_name",
                values="count",
                custom_data=["key"],
                hole=0.62,
            )
            figure.update_traces(
                hovertemplate=(
                    "<b>%{label}</b><br>Requests: %{value}<br>"
                    "Full model ID: %{customdata[0]}<extra></extra>"
                )
            )
            render_chart(figure, THEME, 270, "overview_model_mix")
        else:
            empty_state("No model selection records yet.")
    with col_strategies:
        section_header("Routing strategies", "Recorded strategy distribution")
        strategy_data = pd.DataFrame(summary.get("strategy_distribution", []))
        if not strategy_data.empty:
            strategy_data["display_name"] = strategy_data["key"].map(humanize_identifier)
            fig = px.bar(
                strategy_data,
                x="display_name",
                y="count",
                color="display_name",
                custom_data=["key"],
            )
            fig.update_traces(
                hovertemplate="%{x}<br>Requests: %{y}<br>Strategy key: %{customdata[0]}<extra></extra>"
            )
            fig.update_layout(showlegend=False)
            render_chart(fig, THEME, 270, "overview_strategy_mix")
        else:
            empty_state("No routing strategy records yet.")

    col_activity, col_health = st.columns([1.6, 1])
    with col_activity:
        section_header("Request performance", "Latest records returned by the backend")
        if not recent_df.empty and "created_at_utc" in recent_df and "latency_ms" in recent_df:
            plot_data = recent_df.copy()
            plot_data["created_at_utc"] = pd.to_datetime(
                plot_data["created_at_utc"], utc=True, errors="coerce"
            )
            plot_data["latency_ms"] = pd.to_numeric(plot_data["latency_ms"], errors="coerce")
            plot_data = plot_data.dropna(subset=["created_at_utc", "latency_ms"]).sort_values(
                "created_at_utc"
            )
            if not plot_data.empty:
                fig = px.line(
                    plot_data,
                    x="created_at_utc",
                    y="latency_ms",
                    markers=True,
                    labels={"created_at_utc": "Time (UTC)", "latency_ms": "Latency (ms)"},
                )
                render_chart(fig, THEME, 280, "overview_latency")
            else:
                empty_state("Latency observations are unavailable for the returned records.")
        else:
            empty_state("No request performance history is available yet.")
    with col_health:
        section_header("System status")
        if health_error or not health:
            st.markdown(status_pill("Backend unavailable", "danger"), unsafe_allow_html=True)
            st.caption(health_error or "No health response received.")
        else:
            st.markdown(status_pill("API responding", "success"), unsafe_allow_html=True)
            st.caption(f"Service version {health.get('version', 'unknown')}")
            st.caption(f"Environment: {health.get('environment', 'unknown')}")
            st.caption(f"Execution mode: {health.get('execution_mode', 'unknown')}")
            st.caption(
                f"PII redaction: {'enabled' if health.get('pii_redaction_enabled') else 'not reported'}"
            )

    st.write("")
    section_header("Recent executions", f"{len(recent)} latest")
    if not recent_df.empty:
        visible = [
            column
            for column in (
                "created_at_utc",
                "request_id",
                "selected_model",
                "routing_strategy",
                "status",
                "latency_ms",
                "estimated_cost_usd",
                "input_tokens",
                "output_tokens",
            )
            if column in recent_df.columns
        ]
        display_frame(recent_df[visible])
    else:
        empty_state("No execution records have been persisted yet.")


def page_playground() -> None:
    page_header(
        "AI Playground",
        "Run a controlled query through the router and inspect the complete execution trace.",
        "WORKSPACE / SIMULATION",
    )
    st.markdown(status_pill("Simulated response", "warning"), unsafe_allow_html=True)
    st.caption(
        "No live provider inference is performed. Failures below are deliberate simulation controls."
    )

    input_col, config_col = st.columns([1.25, 0.85])
    with input_col:
        query = st.text_area(
            "Query",
            "Compare REST and GraphQL trade-offs for a mobile app",
            height=158,
            key="playground_query",
            placeholder="Describe the task you want to route...",
        )
    with config_col:
        strategy = st.selectbox(
            "Routing strategy",
            ["multi_objective", "rule_based", "ml", "fixed"],
            key="playground_strategy",
        )
        preference = st.selectbox(
            "Optimization preference",
            ["balanced", "speed_optimized", "cost_optimized"],
            key="playground_preference",
        )
        registry, registry_error = safe_call(api.models)
        model_keys = [model["model_key"] for model in (registry or {}).get("models", [])]
        fixed_model = st.selectbox(
            "Fixed model",
            model_keys,
            disabled=strategy != "fixed" or not model_keys,
            key="playground_fixed_model",
            placeholder="Model registry unavailable",
        )
        if registry_error:
            st.caption(f"Model choices unavailable: {registry_error}")
        simulated_failure = st.selectbox(
            "Inject simulated failure",
            ["none", "timeout", "rate_limited", "provider_error", "invalid_response"],
            key="playground_failure",
        )

    run_col, helper_col = st.columns([1, 2])
    with run_col:
        execute_clicked = st.button(
            "Execute query", icon=":material/play_arrow:", type="primary", width="stretch"
        )
    with helper_col:
        st.caption("The optional failure control is for exercising retry and fallback handling.")
    if execute_clicked:
        if not query.strip():
            st.error("Enter a query before executing.")
        elif strategy == "fixed" and not fixed_model:
            st.error("A fixed model is required for the fixed routing strategy.")
        else:
            payload = {
                "query": query,
                "strategy": strategy,
                "preference": preference,
                "fixed_model": fixed_model if strategy == "fixed" else None,
                "simulated_failure": None if simulated_failure == "none" else simulated_failure,
            }
            with st.spinner("Routing and simulating execution…"):
                result_data, error = safe_call(api.execute, payload)
            if error:
                show_backend_error(error)
            else:
                st.session_state.playground_result = result_data.get("result", {})

    result = st.session_state.get("playground_result")
    if not result:
        empty_state(
            "Execute a query to view the selected model, response metadata, and attempt history."
        )
        return

    st.write("")
    result_col, details_col = st.columns([1.2, 0.9])
    with result_col:
        section_header("Execution result", str(result.get("status", "unknown")).upper())
        st.markdown(status_pill("SIMULATED", "warning"), unsafe_allow_html=True)
        st.code(result.get("response_text") or "No response was returned.", language="text")
        decision = result.get("decision") or {}
        explanation = decision.get("selection_explanation")
        if explanation:
            section_header("Routing explanation")
            routing_explanation(str(explanation))
    with details_col:
        section_header("Selected model")
        st.markdown(f"**{result.get('selected_model') or 'No model selected'}**")
        usage = result.get("usage") or {}
        for start in range(0, 4, 2):
            columns = st.columns(2)
            fields = [
                ("Latency", format_latency(result.get("latency_ms"))),
                ("Estimated cost", format_cost(result.get("estimated_cost_usd"))),
                ("Input tokens", format_count(usage.get("input_tokens"))),
                ("Output tokens", format_count(usage.get("output_tokens"))),
            ]
            for column, (label, value) in zip(columns, fields[start : start + 2], strict=True):
                with column:
                    metric_card(label, value)
        section_header("Execution metadata")
        st.caption(f"Status: {result.get('status', 'unknown')}")
        st.caption(f"Mode: {result.get('execution_mode', 'unknown')}")
        st.caption(
            f"Evidence: {result.get('evidence_mode', result.get('evidence_source', 'not reported'))}"
        )
        st.caption(f"Fallbacks: {len(result.get('fallback_history', []))}")

    with st.expander("Retry and fallback timeline", expanded=True):
        execution_timeline(result.get("attempts", []), result.get("fallback_history", []))


def page_inspector() -> None:
    page_header(
        "Routing Inspector",
        "Trace the real routing decision from extracted query features through candidate scoring.",
        "ROUTING / DECISION TRACE",
    )
    st.caption(
        "Synthetic-trained ML predictions are development-only, not empirical routing accuracy."
    )
    input_col, controls_col = st.columns([1.3, 0.8])
    with input_col:
        query = st.text_area(
            "Query to inspect",
            "Write a Python function that validates JSON",
            height=130,
            key="inspector_query",
        )
    with controls_col:
        strategy = st.selectbox(
            "Strategy", ["multi_objective", "rule_based", "ml", "fixed"], key="inspector_strategy"
        )
        preference = st.selectbox(
            "Optimization preference",
            ["balanced", "speed_optimized", "cost_optimized"],
            key="inspector_preference",
        )
    inspect_clicked = st.button("Inspect routing", icon=":material/account_tree:", type="primary")
    if inspect_clicked:
        if not query.strip():
            st.error("Enter a query to inspect.")
        else:
            decision_data, error = safe_call(
                api.route,
                {"query": query, "strategy": strategy, "preference": preference},
            )
            if error:
                show_backend_error(error)
            else:
                st.session_state.routing_decision = decision_data.get("decision", {})

    decision = st.session_state.get("routing_decision")
    if not decision:
        empty_state(
            "Inspect a query to reveal its routing features, candidates, and selected model."
        )
        return

    feature_summary = decision.get("feature_summary") or {}
    candidates = list(decision.get("candidate_models") or [])
    excluded = list(decision.get("excluded_candidates") or [])
    selected_model = decision.get("selected_model") or "No eligible model selected"
    explanation = str(decision.get("selection_explanation") or "")
    intent = next(
        (
            part.partition("=")[2]
            for part in explanation.split(";")
            if part.strip().startswith("intent=")
        ),
        None,
    )
    flow_diagram(
        [
            ("Query input", f"{feature_summary.get('character_count', '—')} characters"),
            (
                "Feature extraction",
                f"{feature_summary.get('word_count', '—')} words · {feature_summary.get('feature_version', 'version unavailable')}",
            ),
            ("Candidate models", f"{len(candidates)} eligible · {len(excluded)} excluded"),
            ("Routing strategy", str(decision.get("routing_strategy", "not reported"))),
            ("Selected model", selected_model),
        ]
    )

    section_header("Query feature profile", "Only features returned by the routing engine")
    feature_fields = [
        ("Intent", intent),
        ("Complexity", feature_summary.get("estimated_query_complexity")),
        ("Characters", feature_summary.get("character_count")),
        ("Words", feature_summary.get("word_count")),
        ("Sentences", feature_summary.get("sentence_count")),
        ("Question signal", feature_summary.get("question_indicator")),
        ("Programming signal", feature_summary.get("programming_indicator")),
        ("Reasoning signal", feature_summary.get("reasoning_indicator")),
        ("Math signal", feature_summary.get("mathematical_indicator")),
    ]
    for start in range(0, len(feature_fields), 3):
        feature_cols = st.columns(3)
        for column, (label, value) in zip(
            feature_cols, feature_fields[start : start + 3], strict=True
        ):
            with column:
                metric_card(label, str(value) if value is not None else "Not reported")

    st.write("")
    candidate_col, score_col = st.columns([1.35, 0.85])
    with candidate_col:
        section_header("Candidate comparison", "Eligibility and scores from this decision")
        candidate_rows = []
        for candidate in candidates + excluded:
            eligible = candidate.get("eligible")
            candidate_rows.append(
                {
                    "model_key": candidate.get("model_key"),
                    "eligible": (
                        "Eligible"
                        if eligible is True
                        else "Ineligible"
                        if eligible is False
                        else "Not reported"
                    ),
                    "excluded_reasons": ", ".join(candidate.get("excluded_reasons") or []),
                    "predicted_suitability": candidate.get("predicted_suitability"),
                    "estimated_latency_ms": candidate.get("estimated_latency_ms"),
                    "estimated_cost_usd": candidate.get("estimated_cost_usd"),
                    "objective_score": candidate.get("objective_score"),
                    "evidence_mode": candidate.get("evidence_mode"),
                }
            )
        if candidate_rows:
            candidate_frame = pd.DataFrame(candidate_rows)
            display_frame(candidate_frame)
        else:
            empty_state("The router returned no candidate records.")
    with score_col:
        confidence = decision.get("prediction_confidence")
        metric_card(
            "ML confidence",
            f"{float(confidence):.3f}" if confidence is not None else "Not provided",
            "Development-only model output when present",
        )
        section_header("Objective score breakdown")
        scores = decision.get("objective_scores") or {}
        score_rows = [
            {"objective": name, "score": value}
            for name, value in scores.items()
            if value is not None
        ]
        if score_rows:
            display_frame(pd.DataFrame(score_rows))
        else:
            empty_state("This decision did not return numeric objective scores.")

    st.write("")
    section_header("Final routing decision")
    st.markdown(f"**Selected:** `{selected_model}`")
    if decision.get("selection_explanation"):
        routing_explanation(str(decision["selection_explanation"]))
    st.caption(
        f"Evidence mode: {decision.get('evidence_mode', 'not reported')} · Strategy: "
        f"{decision.get('routing_strategy', 'not reported')}"
    )


def page_registry() -> None:
    page_header(
        "Model Registry",
        "Catalog metadata, declared capabilities, pricing references, and verification provenance.",
        "CONTROL PLANE / CATALOG",
    )
    st.caption(
        "Registry verification is historical evidence; it does not assert current runtime availability."
    )
    data, error = safe_call(api.models)
    if error:
        show_backend_error(error)
        return
    model_items = (data or {}).get("models", [])
    if not model_items:
        empty_state("The registry returned no model entries.")
        return

    provider_names = sorted({str(model.get("provider", "unknown")) for model in model_items})
    filter_col, search_col = st.columns([0.75, 1.25])
    with filter_col:
        selected_provider = st.selectbox(
            "Provider", ["All providers", *provider_names], key="registry_provider"
        )
    with search_col:
        search = st.text_input(
            "Search model identifiers",
            key="registry_search",
            placeholder="Filter by model key or provider model ID",
        )
    visible = [
        model
        for model in model_items
        if (selected_provider == "All providers" or model.get("provider") == selected_provider)
        and search.casefold()
        in f"{model.get('model_key', '')} {model.get('provider_model_id', '')}".casefold()
    ]
    st.caption(f"{len(visible)} of {len(model_items)} registry entries")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for model in visible:
        grouped[str(model.get("provider", "unknown"))].append(model)
    for provider, provider_models in sorted(grouped.items()):
        section_header(provider.upper(), f"{len(provider_models)} models")
        rows = []
        for model in provider_models:
            capabilities = model.get("capabilities") or {}
            evidence = model.get("evidence") or {}
            if provider == "ollama":
                runtime_class = "Local provider"
            elif provider == "simulation":
                runtime_class = "Simulation adapter"
            else:
                runtime_class = "Cloud provider catalog"
            rows.append(
                {
                    "model_key": model.get("model_key"),
                    "provider_model_id": model.get("provider_model_id"),
                    "class": runtime_class,
                    "modalities": ", ".join(capabilities.get("modalities") or []),
                    "context_window_tokens": model.get("context_window_tokens")
                    or capabilities.get("max_context_tokens"),
                    "availability": "Not reported",
                    "historical_verification": model.get("verification_status", "not reported"),
                    "evidence_source": evidence.get("evidence_source", "not reported"),
                    "pricing_snapshot_id": model.get("pricing_snapshot_id")
                    or "No snapshot reference",
                }
            )
        display_frame(pd.DataFrame(rows))
        for model in provider_models:
            with st.expander(str(model.get("model_key", "Model details"))):
                capabilities = model.get("capabilities") or {}
                evidence = model.get("evidence") or {}
                info_col, evidence_col = st.columns(2)
                with info_col:
                    st.markdown("**Declared capabilities**")
                    st.json(capabilities)
                with evidence_col:
                    st.markdown("**Evidence and verification**")
                    st.json(
                        {
                            "evidence": evidence,
                            "verification_status": model.get("verification_status"),
                            "pricing_snapshot_id": model.get("pricing_snapshot_id"),
                        }
                    )
    if not visible:
        empty_state("No registry entries match the selected provider and search.")


def page_benchmarks() -> None:
    page_header(
        "Benchmark Lab",
        "Compare routing strategies with bounded simulated executions and download retained artifacts.",
        "EXPERIMENTS / SIMULATION",
    )
    st.markdown(evidence_label("SIMULATION ONLY · NO QUALITY MEASUREMENTS"), unsafe_allow_html=True)
    st.caption(
        "Estimated cost and latency here are simulation outputs, not claims about provider savings or real-world performance."
    )
    config_col, info_col = st.columns([1.15, 0.85])
    with config_col:
        queries = st.text_area(
            "Benchmark queries · one per line",
            "What is 2+2?\nWrite a Python function to reverse a string\nCompare REST and GraphQL trade-offs",
            height=145,
            key="benchmark_queries",
        )
        preference = st.selectbox(
            "Optimization preference",
            ["balanced", "speed_optimized", "cost_optimized"],
            key="benchmark_preference",
        )
        run_clicked = st.button(
            "Run strategy comparison", icon=":material/play_arrow:", type="primary"
        )
    with info_col:
        section_header("Run configuration")
        st.markdown(
            """
            The API evaluates **fixed**, **rule-based**, **ML**, and **multi-objective** strategies.
            Each submitted query is capped at ten by the backend. The run is stored with its
            simulation provenance and can be exported after completion.
            """
        )
    if run_clicked:
        query_list = [line.strip() for line in queries.splitlines() if line.strip()][:10]
        if not query_list:
            st.error("Add at least one query before running the benchmark.")
        else:
            with st.spinner(f"Running {len(query_list)} queries across the routing strategies…"):
                run_data, error = safe_call(
                    api.benchmark_run,
                    {"queries": query_list, "preference": preference},
                )
            if error:
                show_backend_error(error)
            else:
                st.session_state.benchmark_run = run_data

    run_data = st.session_state.get("benchmark_run")
    if run_data:
        st.write("")
        run_summary = (run_data.get("summary") or {}).get("strategies", {})
        section_header("Latest run", str(run_data.get("run_id", "Run complete")))
        st.markdown(status_pill("SIMULATED EVIDENCE", "warning"), unsafe_allow_html=True)
        if run_summary:
            run_frame = pd.DataFrame(
                [{"strategy": key, **metrics} for key, metrics in run_summary.items()]
            )
            run_frame["strategy_label"] = run_frame["strategy"].map(humanize_identifier)
            card_cols = st.columns(min(len(run_frame), 4))
            for column, row in zip(card_cols, run_frame.to_dict(orient="records"), strict=False):
                with column:
                    metric_card(
                        humanize_identifier(row.get("strategy", "Strategy")),
                        format_latency(row.get("avg_latency_ms")),
                        f"Success {float(row.get('success_rate') or 0):.1%} · {int(row.get('fallback_count') or 0)} fallbacks",
                    )
            st.write("")
            latency_col, cost_col = st.columns(2)
            with latency_col:
                section_header("Latency comparison")
                figure = px.bar(
                    run_frame,
                    x="strategy_label",
                    y="avg_latency_ms",
                    color="strategy_label",
                    custom_data=["strategy"],
                )
                figure.update_traces(
                    hovertemplate="%{x}<br>Latency: %{y:.2f} ms<br>Strategy key: %{customdata[0]}<extra></extra>"
                )
                render_chart(figure, THEME, 280, "benchmark_latency")
            with cost_col:
                section_header("Estimated cost comparison")
                cost_values = pd.to_numeric(run_frame["avg_estimated_cost_usd"], errors="coerce")
                cost_max = float(cost_values.max()) if not cost_values.empty else 0.0
                cost_margin = cost_max * 0.15 if cost_max > 0 else 0.000001
                cost_figure = px.bar(
                    run_frame,
                    x="strategy_label",
                    y="avg_estimated_cost_usd",
                    color="strategy_label",
                    custom_data=["strategy"],
                )
                cost_figure.update_yaxes(
                    range=[0, cost_max + cost_margin],
                    tickformat="$,.9f",
                )
                cost_figure.update_traces(
                    hovertemplate="%{x}<br>Estimated cost: $%{y:.9f}<br>Strategy key: %{customdata[0]}<extra></extra>"
                )
                render_chart(cost_figure, THEME, 280, "benchmark_cost")
            reliability_col, fallback_col = st.columns(2)
            with reliability_col:
                section_header("Success rate comparison")
                success_figure = px.bar(
                    run_frame,
                    x="strategy_label",
                    y="success_rate",
                    color="strategy_label",
                    custom_data=["strategy"],
                )
                success_figure.update_yaxes(tickformat=".0%")
                success_figure.update_traces(
                    hovertemplate="%{x}<br>Success rate: %{y:.1%}<br>Strategy key: %{customdata[0]}<extra></extra>"
                )
                render_chart(success_figure, THEME, 260, "benchmark_success")
            with fallback_col:
                section_header("Fallback comparison")
                fallback_figure = px.bar(
                    run_frame,
                    x="strategy_label",
                    y="fallback_count",
                    color="strategy_label",
                    custom_data=["strategy"],
                )
                fallback_figure.update_traces(
                    hovertemplate="%{x}<br>Fallbacks: %{y}<br>Strategy key: %{customdata[0]}<extra></extra>"
                )
                render_chart(fallback_figure, THEME, 260, "benchmark_fallback")
            st.download_button(
                "Download latest run JSON",
                data=json.dumps(run_data, indent=2),
                file_name=f"{run_data.get('run_id', 'benchmark')}.json",
                mime="application/json",
                icon=":material/download:",
            )
        else:
            empty_state("The benchmark completed without strategy summaries.")

    st.write("")
    section_header("Historical benchmark runs")
    results, results_error = safe_call(api.benchmark_results)
    if results_error:
        show_backend_error(results_error)
    elif (results or {}).get("items"):
        historical_rows = []
        for item in results["items"]:
            historical_rows.append(
                {
                    "run_id": item.get("run_id"),
                    "created_at_utc": item.get("created_at_utc"),
                    "scenario_count": item.get("scenario_count"),
                    "evidence_mode": (item.get("summary") or {}).get(
                        "evidence_mode", "not reported"
                    ),
                }
            )
        display_frame(pd.DataFrame(historical_rows))
    else:
        empty_state("No saved benchmark runs are available.")

    st.write("")
    section_header("Benchmark artifacts", "Sanitized JSON artifacts exposed by the backend")
    artifacts, artifacts_error = safe_call(api.benchmark_artifacts)
    if artifacts_error:
        st.warning(f"Benchmark artifacts are currently unavailable: {artifacts_error}")
    elif (artifacts or {}).get("items"):
        artifact_items = artifacts["items"]
        display_frame(pd.DataFrame(artifact_items))
        selected_file = st.selectbox(
            "Artifact to download", [item["file"] for item in artifact_items], key="artifact_file"
        )
        if selected_file:
            artifact, artifact_error = safe_call(api.benchmark_artifact, selected_file)
            if artifact_error:
                show_backend_error(artifact_error)
            else:
                st.download_button(
                    "Download selected artifact",
                    data=json.dumps(artifact, indent=2),
                    file_name=selected_file,
                    mime="application/json",
                    icon=":material/download:",
                )
    else:
        empty_state("The backend did not expose any benchmark artifacts.")


def page_analytics() -> None:
    page_header(
        "Analytics",
        "Explore persisted execution metrics alongside clearly separated development-only evaluation.",
        "OBSERVABILITY / ANALYTICS",
    )
    st.markdown(evidence_label("EXECUTION METRICS ARE SIMULATED"), unsafe_allow_html=True)
    summary, summary_error = safe_call(api.analytics_summary)
    models, models_error = safe_call(api.analytics_models)
    strategies, strategies_error = safe_call(api.analytics_strategies)
    ml, ml_error = safe_call(api.ml_status)
    summary = summary or {}
    recent = pd.DataFrame(summary.get("recent_activity", []))
    model_frame = pd.DataFrame((models or {}).get("items", []))
    strategy_frame = pd.DataFrame((strategies or {}).get("items", []))
    request_total = summary.get("total_requests")
    success_rate = value_number(summary.get("success_rate"))
    recent_tokens = None
    if not recent.empty and {"input_tokens", "output_tokens"}.issubset(recent.columns):
        inputs = pd.to_numeric(recent["input_tokens"], errors="coerce")
        outputs = pd.to_numeric(recent["output_tokens"], errors="coerce")
        if inputs.notna().all() and outputs.notna().all():
            recent_tokens = int((inputs + outputs).sum())
    metric_cols = st.columns(4)
    for column, (label, value, detail) in zip(
        metric_cols,
        [
            ("Recorded requests", format_count(request_total), "All persisted executions"),
            (
                "Success rate",
                f"{success_rate:.1%}" if success_rate is not None else "Unavailable",
                "All persisted executions",
            ),
            ("Token usage", format_count(recent_tokens), f"Latest {len(recent)} records"),
            (
                "Estimated cost",
                format_cost(summary.get("estimated_cost_usd")),
                "Simulation estimates",
            ),
        ],
        strict=True,
    ):
        with column:
            metric_card(label, value, detail)

    if summary_error:
        show_backend_error(summary_error)
    if models_error:
        show_backend_error(models_error)
    if strategies_error:
        show_backend_error(strategies_error)

    st.write("")
    section_header("Execution telemetry", "Persisted request records · simulation evidence")
    histogram_cols = st.columns(2)
    with histogram_cols[0]:
        section_header("Latency distribution", f"Latest {len(recent)} records")
        if not recent.empty and "latency_ms" in recent:
            latency_data = recent.copy()
            latency_data["latency_ms"] = pd.to_numeric(latency_data["latency_ms"], errors="coerce")
            latency_data = latency_data.dropna(subset=["latency_ms"])
            if not latency_data.empty:
                render_chart(
                    px.histogram(
                        latency_data, x="latency_ms", nbins=min(12, max(4, len(latency_data)))
                    ),
                    THEME,
                    290,
                    "analytics_latency",
                )
            else:
                empty_state("Latency values are unavailable in the returned records.")
        else:
            empty_state("No recent latency records are available.")
    with histogram_cols[1]:
        section_header("Estimated cost distribution", f"Latest {len(recent)} records")
        if not recent.empty and "estimated_cost_usd" in recent:
            cost_data = recent.copy()
            cost_data["estimated_cost_usd"] = pd.to_numeric(
                cost_data["estimated_cost_usd"], errors="coerce"
            )
            cost_data = cost_data.dropna(subset=["estimated_cost_usd"])
            if not cost_data.empty:
                cost_min = float(cost_data["estimated_cost_usd"].min())
                cost_max = float(cost_data["estimated_cost_usd"].max())
                cost_span = cost_max - cost_min
                if cost_span == 0:
                    cost_span = max(abs(cost_min) * 0.1, 0.000001)
                cost_figure = px.histogram(
                    cost_data,
                    x="estimated_cost_usd",
                    nbins=min(12, max(4, len(cost_data))),
                )
                cost_figure.update_xaxes(
                    range=[cost_min - cost_span * 0.1, cost_max + cost_span * 0.1],
                    tickformat="$,.9f",
                )
                render_chart(cost_figure, THEME, 290, "analytics_cost")
            else:
                empty_state("Estimated cost values are unavailable in the returned records.")
        else:
            empty_state("No recent estimated cost records are available.")

    distribution_cols = st.columns(2)
    with distribution_cols[0]:
        section_header("Model selection frequency", "All persisted request selections")
        if not model_frame.empty:
            model_frame["display_name"] = model_frame["model"].map(short_model_name)
            model_figure = px.bar(
                model_frame,
                x="display_name",
                y="total",
                color="display_name",
                custom_data=["model"],
            )
            model_figure.update_layout(showlegend=False)
            model_figure.update_traces(
                hovertemplate="%{x}<br>Requests: %{y}<br>Full model ID: %{customdata[0]}<extra></extra>"
            )
            render_chart(model_figure, THEME, 300, "analytics_models")
        else:
            empty_state("No model selection data is available.")
    with distribution_cols[1]:
        section_header("Strategy comparison", "Success and latency by selected strategy")
        if not strategy_frame.empty:
            plot_strategies = strategy_frame.copy()
            plot_strategies["success_rate"] = plot_strategies.apply(
                lambda row: row["successful"] / row["total"] if row.get("total") else None,
                axis=1,
            )
            plot_strategies["strategy_label"] = plot_strategies["strategy"].map(humanize_identifier)
            fig = px.bar(
                plot_strategies,
                x="strategy_label",
                y="success_rate",
                color="strategy_label",
                custom_data=["strategy"],
                labels={"success_rate": "Success rate"},
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
            fig.update_traces(
                hovertemplate="%{x}<br>Success rate: %{y:.1%}<br>Strategy key: %{customdata[0]}<extra></extra>"
            )
            render_chart(fig, THEME, 300, "analytics_strategies")
        else:
            empty_state("No routing strategy comparisons are available.")

    provider_cols = st.columns(2)
    with provider_cols[0]:
        section_header("Provider performance", "Aggregated by selected model/provider")
        if not model_frame.empty:
            provider_rows: dict[str, dict[str, float]] = defaultdict(
                lambda: {"total": 0.0, "successful": 0.0, "latency_sum": 0.0, "fallbacks": 0.0}
            )
            for row in model_frame.to_dict(orient="records"):
                provider = str(row.get("model", "unknown")).split("/", 1)[0]
                count = float(row.get("total") or 0)
                provider_rows[provider]["total"] += count
                provider_rows[provider]["successful"] += float(row.get("successful") or 0)
                provider_rows[provider]["latency_sum"] += (
                    float(row.get("avg_latency_ms") or 0) * count
                )
                provider_rows[provider]["fallbacks"] += float(row.get("fallback_count") or 0)
            provider_table = pd.DataFrame(
                [
                    {
                        "provider": name,
                        "requests": int(stats["total"]),
                        "success_rate": stats["successful"] / stats["total"]
                        if stats["total"]
                        else None,
                        "avg_latency_ms": stats["latency_sum"] / stats["total"]
                        if stats["total"]
                        else None,
                        "fallback_count": int(stats["fallbacks"]),
                    }
                    for name, stats in sorted(provider_rows.items())
                ]
            )
            display_frame(provider_table)
        else:
            empty_state("Provider metrics are unavailable.")
    with provider_cols[1]:
        section_header("Fallback frequency", "Most recent records; not an all-time series")
        if not recent.empty and "fallback_count" in recent:
            fallback_frame = recent.copy()
            fallback_frame["fallback_count"] = pd.to_numeric(
                fallback_frame["fallback_count"], errors="coerce"
            ).fillna(0)
            if fallback_frame["fallback_count"].sum() > 0:
                fallback_frame["request_short_id"] = (
                    fallback_frame["request_id"].astype(str).str.slice(0, 8)
                )
                render_chart(
                    px.bar(
                        fallback_frame,
                        x="request_short_id",
                        y="fallback_count",
                        color="fallback_count",
                    ),
                    THEME,
                    270,
                    "analytics_fallbacks",
                )
            else:
                empty_state("No fallbacks were recorded in the latest request sample.")
        else:
            empty_state("Fallback counts are unavailable for the latest request sample.")

    st.write("")
    section_header(
        "ML development evaluation", "Separate from execution telemetry and real-world accuracy"
    )
    if ml_error:
        show_backend_error(ml_error)
    elif ml:
        st.warning(
            "Synthetic ML development evaluation only. These metrics are not empirical routing accuracy."
        )
        eval_result = ml.get("evaluation") or {}
        meta_cols = st.columns(4)
        evaluation_metrics = [
            ("Algorithm", humanize_identifier(ml.get("algorithm", "not reported"))),
            ("Training samples", format_count(ml.get("training_samples"))),
            ("Validation samples", format_count(ml.get("validation_samples"))),
            ("Test samples", format_count(ml.get("test_samples"))),
        ]
        for column, (label, value) in zip(meta_cols, evaluation_metrics, strict=True):
            with column:
                metric_card(label, value, "Synthetic development data")
        eval_cols = st.columns(2)
        with eval_cols[0]:
            metric_frame = pd.DataFrame(
                [
                    {"metric": name.replace("_", " ").title(), "value": eval_result.get(name)}
                    for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro")
                    if eval_result.get(name) is not None
                ]
            )
            if not metric_frame.empty:
                display_frame(metric_frame)
            else:
                empty_state("ML evaluation metrics were not returned.")
        with eval_cols[1]:
            confusion = eval_result.get("confusion_matrix")
            labels = ml.get("labels") or []
            if confusion and labels:
                render_confusion_matrix(
                    confusion,
                    labels,
                    key="analytics_lr_confusion",
                    height=330,
                )
            else:
                empty_state("A confusion matrix was not provided by the ML status endpoint.")
        if ml.get("note"):
            st.caption(ml["note"])
    else:
        empty_state("No ML development evaluation data is available.")

    st.write("")
    section_header(
        "Logistic Regression and Random Forest comparison",
        "Saved ML development experiment · synthetic evaluation",
    )
    saved_comparison, comparison_error = load_saved_ml_comparison()
    if saved_comparison:
        logistic_metrics = saved_comparison.get("logistic_regression") or {}
        random_forest_metrics = saved_comparison.get("random_forest_comparison") or {}
        comparison_rows = [
            {
                "algorithm": humanize_identifier(metrics.get("algorithm", label)),
                "accuracy": metrics.get("accuracy"),
                "precision_macro": metrics.get("precision_macro"),
                "recall_macro": metrics.get("recall_macro"),
                "f1_macro": metrics.get("f1_macro"),
            }
            for label, metrics in (
                ("Logistic Regression", logistic_metrics),
                ("Random Forest", random_forest_metrics),
            )
            if metrics
        ]
        if comparison_rows:
            st.markdown(
                evidence_label(
                    f"{saved_comparison.get('experiment_id', 'SAVED EXPERIMENT')} · "
                    f"{saved_comparison.get('evidence_mode', 'development-only')}"
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "These synthetic development results are not empirical routing accuracy and "
                "must not be compared as production performance."
            )
            display_frame(pd.DataFrame(comparison_rows))
            confusion_cols = st.columns(2)
            for column, (label, metrics) in zip(
                confusion_cols,
                (
                    ("Logistic Regression", logistic_metrics),
                    ("Random Forest", random_forest_metrics),
                ),
                strict=True,
            ):
                with column:
                    confusion = metrics.get("confusion_matrix")
                    labels = metrics.get("labels") or []
                    section_header(f"{label} confusion matrix")
                    if confusion and labels:
                        render_confusion_matrix(
                            confusion,
                            labels,
                            key=f"saved_{label.lower().replace(' ', '_')}_confusion",
                            height=340,
                        )
                    else:
                        empty_state(f"{label} confusion matrix is not present in the artifact.")
        else:
            empty_state("The saved ML experiment does not contain a complete model comparison.")
    else:
        empty_state(f"Saved ML comparison unavailable: {comparison_error}")

    st.write("")
    section_header("Strategy telemetry", "Backend aggregates across persisted request records")
    if not strategy_frame.empty:
        display_frame(strategy_frame)
    else:
        empty_state("No strategy telemetry records are available.")


def page_history() -> None:
    page_header(
        "Request History",
        "Search persisted, privacy-safe execution records and inspect routing decisions and retry traces.",
        "OPERATIONS / EXECUTION LOG",
    )
    model_col, strategy_col, status_col, page_col = st.columns([1, 1, 0.8, 0.55])
    with model_col:
        model_filter = st.text_input(
            "Model filter", key="history_model", placeholder="Exact model key"
        )
    with strategy_col:
        strategy_filter = st.text_input(
            "Strategy filter", key="history_strategy", placeholder="Exact strategy"
        )
    with status_col:
        status_filter = st.text_input(
            "Status filter", key="history_status", placeholder="success / failure"
        )
    with page_col:
        page_number = st.number_input("Page", min_value=1, value=1, step=1, key="history_page")
    query = st.text_input(
        "Search current page by request ID",
        key="history_search",
        placeholder="Request ID contains…",
    )

    limit = 20
    params: dict[str, Any] = {"limit": limit, "offset": (int(page_number) - 1) * limit}
    if model_filter:
        params["model"] = model_filter
    if strategy_filter:
        params["strategy"] = strategy_filter
    if status_filter:
        params["status"] = status_filter
    data, error = safe_call(api.history, **params)
    if error:
        show_backend_error(error)
        return
    items = (data or {}).get("items", [])
    total = int((data or {}).get("total", 0))
    st.caption(
        f"{total:,} matching records · showing page {int(page_number)} of {max(1, (total + limit - 1) // limit)}"
    )
    if query:
        items = [
            item for item in items if query.casefold() in str(item.get("request_id", "")).casefold()
        ]
    if not items:
        empty_state("No request history matches the current filters.")
        return

    history_frame = pd.DataFrame(items)
    visible = [
        column
        for column in (
            "created_at_utc",
            "request_id",
            "routing_strategy",
            "selected_model",
            "status",
            "latency_ms",
            "estimated_cost_usd",
            "input_tokens",
            "output_tokens",
            "fallback_count",
        )
        if column in history_frame.columns
    ]
    display_frame(history_frame[visible])

    request_ids = [str(item.get("request_id")) for item in items if item.get("request_id")]
    if not request_ids:
        empty_state("Request identifiers were not returned for these records.")
        return
    request_id = st.selectbox("Execution details", request_ids, key="history_detail_request")
    detail_data, detail_error = safe_call(api.history_detail, request_id)
    if detail_error:
        show_backend_error(detail_error)
        return
    item = (detail_data or {}).get("item") or {}
    detail_cols = st.columns([1.1, 0.9])
    with detail_cols[0]:
        section_header("Routing decision")
        decision = item.get("decision_summary") or {}
        st.markdown(
            f"**Model:** `{decision.get('selected_model', item.get('selected_model', 'not reported'))}`"
        )
        st.caption(
            f"Strategy: {decision.get('strategy', item.get('routing_strategy', 'not reported'))}"
        )
        if decision.get("explanation"):
            routing_explanation(str(decision["explanation"]))
        st.caption(
            f"Execution mode: {item.get('execution_mode', 'not reported')} · Evidence: {item.get('evidence_source', 'not reported')}"
        )
    with detail_cols[1]:
        section_header("Sanitized error details")
        if item.get("error_code"):
            st.error(f"{item.get('status', 'failed')}: {item['error_code']}")
        else:
            st.markdown(
                status_pill(
                    str(item.get("status", "unknown")),
                    "success" if item.get("success") else "warning",
                ),
                unsafe_allow_html=True,
            )
            st.caption("No sanitized error code was recorded.")
        st.caption(f"Latency: {format_latency(item.get('latency_ms'))}")
        st.caption(f"Estimated cost: {format_cost(item.get('estimated_cost_usd'))}")
    with st.expander("Attempts, retries, and fallback trace", expanded=True):
        execution_timeline(item.get("attempts") or [], item.get("fallback_history") or [])


PAGES: dict[str, Callable[[], None]] = {
    "Overview": page_overview,
    "AI Playground": page_playground,
    "Routing Inspector": page_inspector,
    "Model Registry": page_registry,
    "Benchmark Lab": page_benchmarks,
    "Analytics": page_analytics,
    "Request History": page_history,
}

PAGES[page]()
