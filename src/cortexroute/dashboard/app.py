# ruff: noqa: E501
"""CortexRoute Streamlit dashboard (simulation-only)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from cortexroute.dashboard.api_client import ApiClient

st.set_page_config(page_title="CortexRoute", page_icon="🧭", layout="wide")

STYLE = """
<style>
.stApp { background: #f5f8fb; }
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
.metric-card { background: white; border: 1px solid #dbe7ef; border-radius: 14px; padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(16,24,40,0.04); }
.metric-label { color: #5f7285; font-size: 0.85rem; margin-bottom: 0.2rem; }
.metric-value { color: #102a43; font-size: 1.7rem; font-weight: 700; }
.badge { display:inline-block; padding:0.2rem 0.55rem; border-radius:999px; font-size:0.75rem; font-weight:600; background:#e6f6f5; color:#0b7285; margin-right:0.4rem; }
.panel { background:white; border:1px solid #dbe7ef; border-radius:14px; padding:1rem; }
.small { color:#5f7285; font-size:0.85rem; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

if "api_base" not in st.session_state:
    st.session_state.api_base = "http://127.0.0.1:8000"


def client() -> ApiClient:
    return ApiClient(base_url=st.session_state.api_base)


def badge(text: str) -> str:
    return f"<span class='badge'>{text}</span>"


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>",
        unsafe_allow_html=True,
    )


def safe_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


with st.sidebar:
    st.markdown("## CortexRoute")
    st.caption("Intelligent model routing — simulation/development mode")
    st.session_state.api_base = st.text_input("Backend URL", st.session_state.api_base)
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "AI Playground",
            "Routing Inspector",
            "Model Registry",
            "Benchmark Lab",
            "Analytics",
            "Request History",
        ],
    )
    st.markdown(badge("Simulation default") + badge("Stage 4B pending"), unsafe_allow_html=True)
    st.caption("No real provider requests. No API keys required.")

st.markdown("# CortexRoute Dashboard")
st.caption("Professional AI routing analytics and simulation control plane.")

api = client()


def page_overview() -> None:
    health, herr = safe_call(api.health)
    summary, serr = safe_call(api.analytics_summary)
    cols = st.columns(5)
    if serr or not summary:
        for c in cols:
            with c:
                metric_card("—", "No data")
        st.error(f"Backend unavailable or error: {serr}")
        return
    with cols[0]:
        metric_card("Total requests", str(summary.get("total_requests", 0)))
    with cols[1]:
        metric_card("Successful", str(summary.get("successful_requests", 0)))
    with cols[2]:
        metric_card("Success rate", f"{summary.get('success_rate', 0) * 100:.1f}%")
    with cols[3]:
        al = summary.get("average_latency_ms")
        metric_card("Avg latency", f"{al:.1f} ms" if al is not None else "—")
    with cols[4]:
        metric_card("Estimated cost", f"${summary.get('estimated_cost_usd', 0):.6f}")
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "<div class='panel'><b>Model usage distribution</b></div>", unsafe_allow_html=True
        )
        md = pd.DataFrame(summary.get("model_usage", []))
        if not md.empty:
            md["key"] = md["key"].fillna("none")
            st.plotly_chart(
                px.pie(md, names="key", values="count", hole=0.45), use_container_width=True
            )
        else:
            st.info("No request data yet.")
    with c2:
        st.markdown(
            "<div class='panel'><b>Routing strategy distribution</b></div>", unsafe_allow_html=True
        )
        sd = pd.DataFrame(summary.get("strategy_distribution", []))
        if not sd.empty:
            st.plotly_chart(px.bar(sd, x="key", y="count", color="key"), use_container_width=True)
        else:
            st.info("No request data yet.")
    c3, c4 = st.columns([2, 1])
    with c3:
        st.subheader("Recent execution activity")
        recent = pd.DataFrame(summary.get("recent_activity", []))
        if not recent.empty:
            show = [
                c
                for c in [
                    "created_at_utc",
                    "request_id",
                    "selected_model",
                    "routing_strategy",
                    "status",
                    "latency_ms",
                    "estimated_cost_usd",
                ]
                if c in recent.columns
            ]
            st.dataframe(recent[show], use_container_width=True, hide_index=True)
        else:
            st.info("No recent activity.")
    with c4:
        st.subheader("Backend health")
        if herr or not health:
            st.error(f"Unhealthy: {herr}")
        else:
            st.success(f"Status: {health.get('status', 'unknown')}")


def page_playground() -> None:
    st.subheader("AI Playground")
    st.caption("Simulation-only execution. No real provider requests.")
    query = st.text_area(
        "Query", "Compare REST and GraphQL trade-offs for a mobile app", height=120
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        strategy = st.selectbox(
            "Routing strategy", ["multi_objective", "rule_based", "ml", "fixed"]
        )
    with c2:
        preference = st.selectbox("Preference", ["balanced", "speed_optimized", "cost_optimized"])
    with c3:
        fixed_model = st.selectbox(
            "Fixed model", ["ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"]
        )
    failure = st.selectbox(
        "Optional simulated failure",
        ["none", "timeout", "rate_limited", "provider_error", "invalid_response"],
    )
    if st.button("Execute", type="primary"):
        with st.spinner("Routing and executing (simulation)..."):
            payload = {
                "query": query,
                "strategy": strategy,
                "preference": preference,
                "fixed_model": fixed_model,
                "simulated_failure": None if failure == "none" else failure,
            }
            data, err = safe_call(api.execute, payload)
        if err:
            st.error(err)
            return
        result = data["result"]
        st.success(f"Status: {result['status']} | Model: {result.get('selected_model')}")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("Latency", f"{(result.get('latency_ms') or 0):.1f} ms")
        with m2:
            metric_card("Est. cost", f"${float(result.get('estimated_cost_usd') or 0):.6f}")
        with m3:
            usage = result.get("usage") or {}
            metric_card("Tokens", str(usage.get("total_tokens", "—")))
        with m4:
            metric_card("Fallbacks", str(len(result.get("fallback_history", []))))
        st.markdown("### Simulated response")
        st.code(result.get("response_text") or "No response")
        st.markdown("### Routing explanation")
        st.write(result.get("decision", {}).get("selection_explanation"))
        st.markdown("### Fallback history")
        st.json(result.get("fallback_history", []))
        st.markdown("### Attempts")
        st.json(result.get("attempts", []))


def page_inspector() -> None:
    st.subheader("Routing Inspector")
    st.caption(
        "Synthetic-trained ML predictions are development-only, not empirical routing accuracy."
    )
    query = st.text_area(
        "Query to inspect", "Write a Python function that validates JSON", height=100
    )
    c1, c2 = st.columns(2)
    with c1:
        strategy = st.selectbox(
            "Strategy", ["multi_objective", "rule_based", "ml", "fixed"], key="insp_strategy"
        )
    with c2:
        preference = st.selectbox(
            "Preference", ["balanced", "speed_optimized", "cost_optimized"], key="insp_pref"
        )
    if st.button("Inspect routing"):
        data, err = safe_call(
            api.route, {"query": query, "strategy": strategy, "preference": preference}
        )
        if err:
            st.error(err)
            return
        d = data["decision"]
        st.markdown("### Extracted query features")
        st.json(d.get("feature_summary"))
        st.markdown("### Candidates / exclusion / scores")
        st.dataframe(
            pd.DataFrame(d.get("candidate_models", [])), use_container_width=True, hide_index=True
        )
        st.markdown("### Final selection explanation")
        st.info(d.get("selection_explanation"))
        st.markdown("### Objective scores")
        st.json(d.get("objective_scores"))
        st.caption(
            f"Prediction confidence: {d.get('prediction_confidence')} | Evidence: {d.get('evidence_mode')}"
        )


def page_registry() -> None:
    st.subheader("Model Registry")
    st.caption("General live execution is not enabled. Evidence status shown per model.")
    data, err = safe_call(api.models)
    if err:
        st.error(err)
        return
    df = pd.DataFrame(data.get("models", []))
    if df.empty:
        st.info("No models registered.")
        return
    st.dataframe(
        df[
            [
                "model_key",
                "provider",
                "provider_model_id",
                "pricing_snapshot_id",
                "verification_status",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )
    for m in data.get("models", []):
        with st.expander(m["model_key"]):
            st.json(m)


def page_benchmarks() -> None:
    st.subheader("Benchmark Lab")
    st.caption("Bounded simulation comparisons only. No fabricated quality measurements.")
    queries = st.text_area(
        "Queries (one per line)",
        "What is 2+2?\nWrite a Python function to reverse a string\nCompare REST and GraphQL trade-offs",
        height=120,
    )
    preference = st.selectbox(
        "Preference", ["balanced", "speed_optimized", "cost_optimized"], key="bench_pref"
    )
    if st.button("Run benchmark"):
        ql = [q.strip() for q in queries.splitlines() if q.strip()][:10]
        data, err = safe_call(api.benchmark_run, {"queries": ql, "preference": preference})
        if err:
            st.error(err)
            return
        st.success(f"Run {data['run_id']} complete")
        s = data["summary"]["strategies"]
        df = pd.DataFrame([{"strategy": k, **v} for k, v in s.items()])
        st.dataframe(df, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.bar(df, x="strategy", y="avg_latency_ms", title="Avg latency (ms)"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                px.bar(df, x="strategy", y="success_rate", title="Success rate"),
                use_container_width=True,
            )
    results, err = safe_call(api.benchmark_results)
    if not err and results.get("items"):
        st.markdown("### Previous benchmark runs")
        st.json(results["items"][:5])
    arts, aerr = safe_call(api.benchmark_artifacts)
    if not aerr and arts.get("items"):
        st.markdown("### Benchmark artifacts (sanitized)")
        af = pd.DataFrame(arts["items"])
        st.dataframe(af, use_container_width=True, hide_index=True)
        sel = st.selectbox("Download artifact", [i["file"] for i in arts["items"]])
        if sel:
            art, derr = safe_call(api.benchmark_artifact, sel)
            if not derr and art:
                st.download_button(
                    "Download JSON",
                    data=json.dumps(art, indent=2),
                    file_name=sel,
                    mime="application/json",
                )


def page_analytics() -> None:
    st.subheader("Analytics")
    st.caption(
        "Simulated metrics separated from measured provider observations. ML metrics are development-only."
    )
    summary, err = safe_call(api.analytics_summary)
    if err:
        st.error(err)
        return
    models, _ = safe_call(api.analytics_models)
    strategies, _ = safe_call(api.analytics_strategies)
    ml, _ = safe_call(api.ml_status)
    recent = pd.DataFrame(summary.get("recent_activity", []))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Latency distribution")
        if not recent.empty and "latency_ms" in recent.columns:
            st.plotly_chart(
                px.histogram(recent, x="latency_ms", nbins=10), use_container_width=True
            )
        else:
            st.info("No data")
    with c2:
        st.markdown("#### Estimated cost distribution")
        if not recent.empty and "estimated_cost_usd" in recent.columns:
            recent["estimated_cost_usd"] = pd.to_numeric(
                recent["estimated_cost_usd"], errors="coerce"
            )
            st.plotly_chart(
                px.histogram(recent, x="estimated_cost_usd", nbins=10), use_container_width=True
            )
        else:
            st.info("No data")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Model selection frequency")
        mdf = pd.DataFrame(models.get("items", [])) if models else pd.DataFrame()
        if not mdf.empty:
            st.plotly_chart(px.bar(mdf, x="model", y="total"), use_container_width=True)
        else:
            st.info("No data")
    with c4:
        st.markdown("#### Routing strategy comparison")
        sdf = pd.DataFrame(strategies.get("items", [])) if strategies else pd.DataFrame()
        if not sdf.empty:
            st.plotly_chart(px.bar(sdf, x="strategy", y="total"), use_container_width=True)
        else:
            st.info("No data")
    st.markdown("#### ML development evaluation metrics")
    if ml:
        st.warning(
            "Synthetic rule-derived dataset; small test set; not group-aware split; not empirical routing accuracy."
        )
        st.json(ml.get("evaluation"))
        cm = (ml.get("evaluation") or {}).get("confusion_matrix")
        labels = ml.get("labels") or []
        if cm and labels:
            st.plotly_chart(
                px.imshow(
                    cm, x=labels, y=labels, text_auto=True, title="Confusion matrix (dev-only)"
                ),
                use_container_width=True,
            )
    st.markdown("#### Latest benchmark artifact")
    arts, aerr = safe_call(api.benchmark_artifacts)
    if not aerr and arts.get("items"):
        art, derr = safe_call(api.benchmark_artifact, arts["items"][0]["file"])
        if not derr and art:
            ss = art.get("strategy_summaries", {})
            if ss:
                bdf = pd.DataFrame(
                    [
                        {
                            "strategy": k,
                            **{kk: vv for kk, vv in v.items() if not isinstance(vv, dict)},
                        }
                        for k, v in ss.items()
                    ]
                )
                st.dataframe(bdf, use_container_width=True, hide_index=True)
    else:
        st.info("No benchmark artifacts found.")


def page_history() -> None:
    st.subheader("Request History")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model = st.text_input("Model filter", "")
    with c2:
        strategy = st.text_input("Strategy filter", "")
    with c3:
        status = st.text_input("Status filter", "")
    with c4:
        page_num = st.number_input("Page", min_value=1, value=1, step=1)
    limit = 20
    offset = (int(page_num) - 1) * limit
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if model:
        params["model"] = model
    if strategy:
        params["strategy"] = strategy
    if status:
        params["status"] = status
    data, err = safe_call(api.history, **params)
    if err:
        st.error(err)
        return
    items = data.get("items", [])
    st.caption(f"Total: {data.get('total', 0)}")
    if not items:
        st.info("No history found.")
        return
    df = pd.DataFrame(items)
    show = [
        c
        for c in [
            "created_at_utc",
            "request_id",
            "routing_strategy",
            "selected_model",
            "status",
            "latency_ms",
            "estimated_cost_usd",
            "fallback_count",
        ]
        if c in df.columns
    ]
    st.dataframe(df[show], use_container_width=True, hide_index=True)
    rid = st.selectbox("Request details", [i["request_id"] for i in items])
    if rid:
        detail, derr = safe_call(api.history_detail, rid)
        if derr:
            st.error(derr)
        else:
            item = detail["item"]
            st.markdown("#### Routing decision summary")
            st.json(item.get("decision_summary"))
            st.markdown("#### Execution attempts")
            st.json(item.get("attempts"))
            st.markdown("#### Sanitized failure details")
            st.json({"status": item.get("status"), "error_code": item.get("error_code")})


PAGES = {
    "Overview": page_overview,
    "AI Playground": page_playground,
    "Routing Inspector": page_inspector,
    "Model Registry": page_registry,
    "Benchmark Lab": page_benchmarks,
    "Analytics": page_analytics,
    "Request History": page_history,
}

PAGES[page]()
