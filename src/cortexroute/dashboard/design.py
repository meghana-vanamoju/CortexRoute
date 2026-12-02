"""Reusable presentation primitives for the Streamlit dashboard."""

from __future__ import annotations

from html import escape

import plotly.graph_objects as go
import streamlit as st

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "background": "#090F1C",
        "sidebar": "#101827",
        "surface": "#131E30",
        "elevated": "#19263A",
        "hover": "#202E45",
        "table_header": "#202E45",
        "table_row": "#131E30",
        "table_alt": "#19263A",
        "accent": "#818CF8",
        "accent_text": "#090F1C",
        "teal": "#2DD4BF",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "border": "#26364C",
        "control_border": "#64748B",
        "grid": "#26364C",
        "info_background": "#1D2A4D",
        "info_text": "#C7D2FE",
        "success": "#34D399",
        "success_background": "#12352F",
        "warning": "#FBBF24",
        "warning_background": "#352B17",
        "danger": "#FB7185",
        "danger_background": "#351C2A",
        "code_background": "#19263A",
        "code_text": "#C7D2FE",
        "chart_1": "#818CF8",
        "chart_2": "#2DD4BF",
        "chart_3": "#A5B4FC",
        "chart_4": "#5EEAD4",
        "chart_5": "#6366F1",
        "chart_6": "#0F766E",
        "chart_7": "#C7D2FE",
        "chart_8": "#99F6E4",
        "chart_9": "#4F46E5",
        "chart_10": "#14B8A6",
    },
    "light": {
        "background": "#F5F7FB",
        "sidebar": "#FFFFFF",
        "surface": "#FFFFFF",
        "elevated": "#F8FAFC",
        "hover": "#F1F5F9",
        "table_header": "#E8EDF5",
        "table_row": "#FFFFFF",
        "table_alt": "#F8FAFC",
        "accent": "#4F46E5",
        "accent_text": "#FFFFFF",
        "teal": "#0D9488",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#E2E8F0",
        "control_border": "#64748B",
        "grid": "#E2E8F0",
        "info_background": "#EEF2FF",
        "info_text": "#312E81",
        "success": "#065F46",
        "success_background": "#ECFDF5",
        "warning": "#92400E",
        "warning_background": "#FFFBEB",
        "danger": "#991B1B",
        "danger_background": "#FEF2F2",
        "code_background": "#EEF2FF",
        "code_text": "#4338CA",
        "chart_1": "#4F46E5",
        "chart_2": "#0D9488",
        "chart_3": "#6366F1",
        "chart_4": "#14B8A6",
        "chart_5": "#818CF8",
        "chart_6": "#0F766E",
        "chart_7": "#4338CA",
        "chart_8": "#5EEAD4",
        "chart_9": "#A5B4FC",
        "chart_10": "#312E81",
    },
}


def theme_css(theme: str) -> str:
    colors = THEMES[theme]
    return f"""
    <style>
    :root {{
      color-scheme: {"dark" if theme == "dark" else "light"};
      --cr-bg: {colors["background"]};
      --cr-sidebar: {colors["sidebar"]};
      --cr-surface: {colors["surface"]};
      --cr-elevated: {colors["elevated"]};
      --cr-hover: {colors["hover"]};
      --cr-table-header: {colors["table_header"]};
      --cr-table-row: {colors["table_row"]};
      --cr-table-alt: {colors["table_alt"]};
      --cr-accent: {colors["accent"]};
      --cr-accent-text: {colors["accent_text"]};
      --cr-teal: {colors["teal"]};
      --cr-text: {colors["text"]};
      --cr-muted: {colors["muted"]};
      --cr-border: {colors["border"]};
      --cr-control-border: {colors["control_border"]};
      --cr-success: {colors["success"]};
      --cr-warning: {colors["warning"]};
      --cr-danger: {colors["danger"]};
      --cr-info-background: {colors["info_background"]};
      --cr-info-text: {colors["info_text"]};
      --cr-success-background: {colors["success_background"]};
      --cr-warning-background: {colors["warning_background"]};
      --cr-danger-background: {colors["danger_background"]};
      --cr-code-background: {colors["code_background"]};
      --cr-code-text: {colors["code_text"]};
      --background-color: {colors["background"]};
      --secondary-background-color: {colors["surface"]};
      --text-color: {colors["text"]};
      --primary-color: {colors["accent"]};
      --border-color: {colors["border"]};
      --code-background-color: {colors["code_background"]};
      --code-text-color: {colors["code_text"]};
      --red-color: {colors["danger"]};
      --red-background-color: {colors["danger_background"]};
      --red-text-color: {colors["danger"]};
      --green-color: {colors["success"]};
      --green-background-color: {colors["success_background"]};
      --green-text-color: {colors["success"]};
      --yellow-color: {colors["warning"]};
      --yellow-background-color: {colors["warning_background"]};
      --yellow-text-color: {colors["warning"]};
    }}
    .stApp, [data-testid="stAppViewContainer"] {{
      background: var(--cr-bg);
      color: var(--cr-text);
    }}
    body, [data-testid="stMain"], [data-testid="stMainBlockContainer"] {{
      background: var(--cr-bg);
      color: var(--cr-text);
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{
      background: var(--cr-sidebar);
      color: var(--cr-text);
      border-right: 1px solid var(--cr-border);
    }}
    [data-testid="stSidebarContent"] {{
      padding-top: 0.25rem;
      background: var(--cr-sidebar);
    }}
    [data-testid="stSidebarHeader"] {{
      height: 2.5rem;
      min-height: 2.5rem;
      margin-bottom: 0;
    }}
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] *,
    [data-testid="stSidebar"] [data-testid="stToggle"] *,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] *,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
      color: var(--cr-text) !important;
    }}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 0.42rem; }}
    .block-container {{
      max-width: 1600px;
      padding-top: 1.6rem;
      padding-bottom: 2.4rem;
    }}
    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {{
      color: var(--cr-text);
    }}
    h1 {{ font-size: 1.8rem; letter-spacing: -0.035em; }}
    h2 {{ font-size: 1.35rem; letter-spacing: -0.025em; }}
    h3 {{ font-size: 1.05rem; letter-spacing: -0.015em; }}
    [data-testid="stCaptionContainer"], .stCaption {{ color: var(--cr-muted); }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] .stCaption {{ color: var(--cr-muted) !important; }}
    [data-testid="stVerticalBlock"] {{ gap: 0.8rem; }}
    [data-testid="stHorizontalBlock"] {{ gap: 0.8rem; }}
    .cr-brand {{
      display:flex; align-items:center; gap:0.65rem;
      margin:0 0 0.2rem; padding:0.15rem 0 0.8rem;
      border-bottom:1px solid var(--cr-border);
      transform:translateY(-1.5rem);
    }}
    .cr-logo {{
      width:2.3rem; height:2.3rem; display:grid; place-items:center;
      color:var(--cr-accent); background:var(--cr-elevated);
      border:1px solid var(--cr-border); border-radius:0.65rem;
    }}
    .cr-brand-name {{
      font-size:1.45rem; line-height:1.1; font-weight:700; letter-spacing:-0.035em;
    }}
    .cr-brand-subtitle {{ font-size:0.68rem; color:var(--cr-muted); margin-top:0.05rem; }}
    .cr-kicker {{
      color:var(--cr-accent); font-size:0.68rem; font-weight:700;
      letter-spacing:0.11em; text-transform:uppercase; margin-bottom:0.25rem;
    }}
    .cr-page-title {{
      font-size:1.8rem; line-height:1.15; font-weight:700; letter-spacing:-0.04em;
    }}
    .cr-page-subtitle {{ color:var(--cr-muted); font-size:0.88rem; margin-top:0.35rem; }}
    .cr-page-head {{ margin:0.1rem 0 1.2rem; }}
    .cr-section-head {{
      display:flex; align-items:center; justify-content:space-between;
      gap:0.7rem; margin:0.25rem 0 0.65rem;
    }}
    .cr-section-title {{ font-size:0.98rem; font-weight:650; }}
    .cr-section-note {{ color:var(--cr-muted); font-size:0.73rem; }}
    .cr-metric {{
      height:100%; min-height:7.1rem; padding:0.9rem 1rem;
      background:var(--cr-surface); border:1px solid var(--cr-border);
      border-radius:0.65rem; box-shadow:0 2px 8px rgba(0,0,0,0.07);
    }}
    .cr-metric-label {{ color:var(--cr-muted); font-size:0.76rem; font-weight:550; }}
    .cr-metric-value {{
      color:var(--cr-text); font-size:1.45rem; line-height:1.35;
      font-weight:700; letter-spacing:-0.035em; margin-top:0.45rem;
      overflow-wrap:anywhere;
    }}
    .cr-metric-detail {{ color:var(--cr-muted); font-size:0.69rem; margin-top:0.15rem; }}
    .cr-panel {{
      background:var(--cr-surface); border:1px solid var(--cr-border);
      border-radius:0.65rem; padding:0.9rem 1rem;
    }}
    .cr-provider {{
      background:var(--cr-surface); border:1px solid var(--cr-border);
      border-radius:0.65rem; padding:0.85rem 0.95rem;
      border-top:2px solid var(--cr-teal);
    }}
    .cr-provider-name {{ font-weight:650; font-size:0.9rem; }}
    .cr-provider-meta {{ color:var(--cr-muted); font-size:0.75rem; margin-top:0.35rem; }}
    .cr-pill {{
      display:inline-flex; align-items:center; gap:0.35rem;
      padding:0.2rem 0.48rem; border-radius:999px;
      border:1px solid var(--cr-border); background:var(--cr-elevated);
      color:var(--cr-muted); font-size:0.68rem; font-weight:650;
      line-height:1.25; white-space:nowrap;
    }}
    .cr-pill.success {{ color:var(--cr-success); }}
    .cr-pill.warning {{ color:var(--cr-warning); }}
    .cr-pill.danger {{ color:var(--cr-danger); }}
    .cr-explanation {{
      padding:0.8rem 0.9rem;
      color:var(--cr-info-text);
      background:var(--cr-info-background);
      border:1px solid var(--cr-border);
      border-left:3px solid var(--cr-accent);
      border-radius:0.55rem;
      font-size:0.84rem;
    }}
    .cr-explanation-list {{ display:grid; gap:0.4rem; margin:0; }}
    .cr-explanation-row {{
      display:grid; grid-template-columns:minmax(7rem, 0.32fr) 1fr;
      gap:0.7rem; overflow-wrap:anywhere;
    }}
    .cr-explanation-token {{
      width:fit-content;
      padding:0.14rem 0.42rem;
      color:var(--cr-info-text);
      background:var(--cr-elevated);
      border:1px solid var(--cr-border);
      border-radius:0.35rem;
      font-size:0.76rem;
      overflow-wrap:anywhere;
    }}
    .cr-explanation-key {{ color:var(--cr-info-text); font-weight:650; }}
    .cr-explanation-value {{ color:var(--cr-info-text); }}
    .cr-flow {{
      display:flex; align-items:stretch; gap:0.45rem; overflow-x:auto;
      padding:0.4rem 0 0.7rem;
    }}
    .cr-flow-step {{
      flex:1 0 9rem; min-width:8rem; padding:0.7rem 0.75rem;
      background:var(--cr-surface); border:1px solid var(--cr-border);
      border-radius:0.55rem;
    }}
    .cr-flow-label {{
      color:var(--cr-muted); font-size:0.64rem; font-weight:700;
      letter-spacing:0.06em; text-transform:uppercase;
    }}
    .cr-flow-value {{
      color:var(--cr-text); font-size:0.77rem; font-weight:600;
      margin-top:0.35rem; overflow-wrap:anywhere;
    }}
    .cr-flow-arrow {{ align-self:center; color:var(--cr-accent); font-size:1rem; }}
    .cr-empty {{
      color:var(--cr-muted); padding:1rem; text-align:center;
      background:var(--cr-surface); border:1px dashed var(--cr-border);
      border-radius:0.6rem; font-size:0.82rem;
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
      border:1px solid var(--cr-border);
      border-radius:0.55rem;
      overflow:hidden;
      background:var(--cr-surface);
    }}
    [data-testid="stElementToolbar"] button {{
      color:var(--cr-muted);
      background:var(--cr-surface);
      border:1px solid var(--cr-control-border);
    }}
    [data-testid="stElementToolbar"] button:hover {{
      color:var(--cr-text);
      background:var(--cr-hover);
      border-color:var(--cr-accent);
    }}
    [data-testid="stTable"] table {{
      color:var(--cr-text);
      background:var(--cr-surface);
    }}
    [data-testid="stTable"] th {{
      color:var(--cr-text);
      background:var(--cr-table-header);
      border-color:var(--cr-border);
    }}
    [data-testid="stTable"] td {{
      color:var(--cr-text);
      background:var(--cr-table-row);
      border-color:var(--cr-border);
    }}
    [data-testid="stTable"] tbody tr:nth-child(even) td {{
      background:var(--cr-table-alt);
    }}
    [data-testid="stDataFrame"] {{
      --gdg-bg-cell:var(--cr-table-row);
      --gdg-bg-cell-medium:var(--cr-table-alt);
      --gdg-bg-header:var(--cr-table-header);
      --gdg-text-dark:var(--cr-text);
      --gdg-text-medium:var(--cr-muted);
      --gdg-border-color:var(--cr-border);
    }}
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input,
    [data-testid="stTimeInput"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {{
      background:var(--cr-elevated); color:var(--cr-text);
      border:1px solid var(--cr-control-border); border-radius:0.5rem;
    }}
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {{ color:var(--cr-muted); opacity:1; }}
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus,
    [data-testid="stNumberInput"] input:focus, [data-testid="stDateInput"] input:focus {{
      border-color:var(--cr-accent); box-shadow:0 0 0 1px var(--cr-accent);
    }}
    [data-testid="stSelectbox"] [role="group"],
    [data-testid="stMultiSelect"] [role="group"] {{
      background:var(--cr-elevated) !important;
      color:var(--cr-text) !important;
      border:1px solid var(--cr-control-border) !important;
      border-radius:0.5rem !important;
    }}
    [data-testid="stSelectbox"] [role="group"]:focus-within,
    [data-testid="stMultiSelect"] [role="group"]:focus-within {{
      border-color:var(--cr-accent) !important;
      box-shadow:0 0 0 1px var(--cr-accent) !important;
    }}
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stMultiSelect"] [role="combobox"] {{
      color:var(--cr-text) !important;
      background:transparent !important;
      border-color:transparent !important;
    }}
    [data-testid="stSelectbox"] [role="group"] button,
    [data-testid="stMultiSelect"] [role="group"] button {{
      color:var(--cr-muted) !important;
      background:transparent !important;
    }}
    [data-baseweb="select"] input {{ color:var(--cr-text); }}
    [data-baseweb="select"] svg {{ fill:var(--cr-muted); }}
    [data-testid="stNumberInput"] button {{
      color:var(--cr-text);
      background:var(--cr-elevated);
      border-color:var(--cr-control-border);
    }}
    [data-testid="stSlider"] [role="slider"] {{
      background:var(--cr-accent);
      border-color:var(--cr-accent);
    }}
    [data-testid="stCheckbox"] label, [data-testid="stRadio"] label,
    [data-testid="stToggle"] label {{ color:var(--cr-text); }}
    label, [data-testid="stCheckbox"] label, [data-testid="stRadio"] label,
    [data-testid="stToggle"] label, [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] * {{ color:var(--cr-text) !important; }}
    [data-testid="stCheckbox"] [role="checkbox"],
    [data-testid="stRadio"] [role="radio"] {{ border-color:var(--cr-control-border); }}
    [data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"],
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] {{
      background:var(--cr-accent);
      border-color:var(--cr-accent);
    }}
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {{
      border-radius:0.5rem; border-color:var(--cr-control-border); font-weight:600;
      transition:background-color 120ms ease, border-color 120ms ease;
    }}
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stDownloadButton"] button[kind="primary"] {{
      background:var(--cr-accent); border-color:var(--cr-accent); color:var(--cr-accent-text);
    }}
    [data-testid="stButton"] button:not([kind="primary"]),
    [data-testid="stDownloadButton"] button:not([kind="primary"]) {{
      background:var(--cr-surface); color:var(--cr-text);
    }}
    [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {{
      border-color:var(--cr-accent);
      background-color:var(--cr-hover);
    }}
    [data-testid="stButton"] button[kind="primary"]:hover,
    [data-testid="stDownloadButton"] button[kind="primary"]:hover {{
      background-color:var(--cr-accent);
      filter:brightness(1.08);
    }}
    [data-testid="stAlert"] {{
      border:1px solid var(--cr-border); border-radius:0.55rem;
      background:var(--cr-surface);
    }}
    [data-testid^="stAlertContent"] {{ border-radius:0.45rem; }}
    [data-testid="stAlertContentInfo"] {{
      color:var(--cr-info-text); background:var(--cr-info-background);
      border-left:3px solid var(--cr-accent);
    }}
    [data-testid="stAlertContentSuccess"] {{
      color:var(--cr-success); background:var(--cr-success-background);
      border-left:3px solid var(--cr-success);
    }}
    [data-testid="stAlertContentWarning"] {{
      color:var(--cr-warning); background:var(--cr-warning-background);
      border-left:3px solid var(--cr-warning);
    }}
    [data-testid="stAlertContentError"] {{
      color:var(--cr-danger); background:var(--cr-danger-background);
      border-left:3px solid var(--cr-danger);
    }}
    [data-testid^="stAlertContent"] p,
    [data-testid^="stAlertContent"] svg {{ color:inherit; fill:currentColor; }}
    [data-testid="stExpander"] {{
      background:var(--cr-surface); border:1px solid var(--cr-control-border);
      border-radius:0.55rem;
    }}
    [data-testid="stExpander"] summary:hover {{ background:var(--cr-hover); }}
    [data-testid="stTabs"] [role="tab"] {{ color:var(--cr-muted); }}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {{ color:var(--cr-accent); }}
    [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"] {{
      background:var(--cr-surface);
      border:1px solid var(--cr-control-border);
      color:var(--cr-text);
      box-shadow:0 8px 24px rgba(0,0,0,0.18);
    }}
    [role="option"] {{ color:var(--cr-text); background:var(--cr-surface); }}
    [role="option"]:hover, [role="option"][aria-selected="true"],
    [data-baseweb="menu"] [role="menuitem"]:hover {{
      color:var(--cr-text);
      background:var(--cr-hover);
    }}
    [role="tooltip"], [data-testid="stTooltipContent"] {{
      color:var(--cr-text);
      background:var(--cr-elevated);
      border:1px solid var(--cr-control-border);
    }}
    [data-baseweb="tag"] {{
      color:var(--cr-text);
      background:var(--cr-elevated);
      border:1px solid var(--cr-control-border);
    }}
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stCode"] {{
      color:var(--cr-code-text);
      background:var(--cr-code-background);
      border-color:var(--cr-border);
    }}
    [data-testid="stCode"] pre {{
      color:var(--cr-text);
      background:var(--cr-elevated);
      border:1px solid var(--cr-border);
    }}
    [data-testid="stCode"] pre code {{
      color:var(--cr-text);
      background:transparent;
    }}
    [data-testid="stPlotlyChart"] {{ border-radius:0.55rem; overflow:hidden; }}
    [data-testid="stProgress"] > div > div {{ background:var(--cr-accent); }}
    [data-testid="stSpinner"] {{ color:var(--cr-accent); }}
    hr {{ border-color:var(--cr-border); }}
    ::selection {{ color:var(--cr-text); background:var(--cr-accent); }}
    * {{ scrollbar-color:var(--cr-border) var(--cr-surface); }}
    *::-webkit-scrollbar {{ width:0.65rem; height:0.65rem; }}
    *::-webkit-scrollbar-track {{ background:var(--cr-surface); }}
    *::-webkit-scrollbar-thumb {{
      background:var(--cr-border);
      border:2px solid var(--cr-surface);
      border-radius:0.5rem;
    }}
    [data-testid="stSidebar"] [data-testid="stButton"] button {{
      min-height:2.05rem;
      padding:0.32rem 0.55rem;
      font-size:0.84rem;
    }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ line-height:1.25; }}
    @media (max-width: 760px) {{
      .block-container {{ padding:1rem 0.85rem 1.6rem; }}
      .cr-page-title {{ font-size:1.5rem; }}
      .cr-metric {{ min-height:6.4rem; padding:0.75rem; }}
      .cr-metric-value {{ font-size:1.2rem; }}
      [data-testid="stHorizontalBlock"] {{ gap:0.5rem; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      *, *::before, *::after {{ scroll-behavior:auto !important; transition:none !important; }}
    }}
    </style>
    """


def page_header(title: str, subtitle: str, section: str) -> None:
    st.markdown(
        f"""
        <div class="cr-page-head">
          <div class="cr-kicker">{escape(section)}</div>
          <div class="cr-page-title">{escape(title)}</div>
          <div class="cr-page-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, note: str | None = None) -> None:
    note_markup = f'<span class="cr-section-note">{escape(note)}</span>' if note else ""
    st.markdown(
        f'<div class="cr-section-head"><span class="cr-section-title">'
        f"{escape(title)}</span>{note_markup}</div>",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, detail: str | None = None) -> None:
    detail_markup = f'<div class="cr-metric-detail">{escape(detail)}</div>' if detail else ""
    st.markdown(
        f"""
        <div class="cr-metric">
          <div class="cr-metric-label">{escape(label)}</div>
          <div class="cr-metric-value">{escape(value)}</div>
          {detail_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_pill(label: str, state: str = "neutral") -> str:
    allowed = {"success", "warning", "danger", "neutral"}
    class_name = state if state in allowed else "neutral"
    return f'<span class="cr-pill {class_name}">{escape(label)}</span>'


def evidence_label(label: str) -> str:
    return status_pill(label, "warning")


def empty_state(message: str) -> None:
    st.markdown(f'<div class="cr-empty">{escape(message)}</div>', unsafe_allow_html=True)


def routing_explanation(explanation: str) -> None:
    parts = [part.strip() for part in explanation.split(";") if part.strip()]
    pairs = [part.partition("=") for part in parts]
    if parts and any(separator and key.strip() for key, separator, _ in pairs):
        rows = []
        for part, (key, separator, value) in zip(parts, pairs, strict=True):
            if separator and key.strip():
                rows.append(
                    '<div class="cr-explanation-row">'
                    f'<span class="cr-explanation-key">{escape(key.strip())}</span>'
                    f'<span class="cr-explanation-value">{escape(value.strip())}</span>'
                    "</div>"
                )
            else:
                rows.append(f'<div class="cr-explanation-token">{escape(part)}</div>')
        content = f'<div class="cr-explanation-list">{"".join(rows)}</div>'
    else:
        content = escape(explanation)
    st.markdown(
        f'<div class="cr-explanation" role="note">{content}</div>',
        unsafe_allow_html=True,
    )


def provider_card(name: str, requests: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="cr-provider">
          <div class="cr-provider-name">{escape(name)}</div>
          <div class="cr-metric-value" style="font-size:1.2rem;margin-top:0.3rem">
            {escape(requests)}
          </div>
          <div class="cr-provider-meta">{escape(detail)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def flow_diagram(steps: list[tuple[str, str]]) -> None:
    markup: list[str] = ['<div class="cr-flow">']
    for index, (label, value) in enumerate(steps):
        if index:
            markup.append('<span class="cr-flow-arrow" aria-hidden="true">→</span>')
        markup.append(
            '<div class="cr-flow-step">'
            f'<div class="cr-flow-label">{escape(label)}</div>'
            f'<div class="cr-flow-value">{escape(value)}</div></div>'
        )
    markup.append("</div>")
    st.markdown("".join(markup), unsafe_allow_html=True)


def apply_chart_theme(
    figure: go.Figure,
    theme: str,
    height: int = 300,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    colors = THEMES[theme]
    colorway = [colors[f"chart_{index}"] for index in range(1, 11)]
    figure.update_layout(
        template="plotly_dark" if theme == "dark" else "plotly_white",
        height=height,
        margin=margin or {"l": 8, "r": 8, "t": 28, "b": 8},
        paper_bgcolor=colors["surface"],
        plot_bgcolor=colors["surface"],
        font={
            "family": "Inter, ui-sans-serif, system-ui, sans-serif",
            "color": colors["text"],
            "size": 11,
        },
        colorway=colorway,
        legend={"font": {"color": colors["muted"]}, "bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"bgcolor": colors["elevated"], "font": {"color": colors["text"]}},
    )
    figure.update_coloraxes(
        colorbar={
            "tickfont": {"color": colors["muted"]},
            "title": {"font": {"color": colors["text"]}},
        }
    )
    figure.update_xaxes(
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
        linecolor=colors["border"],
        tickfont={"color": colors["muted"]},
        title_font={"color": colors["text"]},
    )
    figure.update_yaxes(
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
        linecolor=colors["border"],
        tickfont={"color": colors["muted"]},
        title_font={"color": colors["text"]},
    )
    return figure


def render_chart(
    figure: go.Figure,
    theme: str,
    height: int = 300,
    key: str | None = None,
    margin: dict[str, int] | None = None,
) -> None:
    st.plotly_chart(
        apply_chart_theme(figure, theme, height, margin),
        width="stretch",
        config={"displaylogo": False, "responsive": True},
        key=key,
    )
