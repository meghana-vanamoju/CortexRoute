# UI Redesign Validation (feature/ui-redesign)

## Scope
Validation of the user-approved CortexRoute dashboard redesign. No redesign changes made; approved UI preserved.

## Design system
- Shared tokens/components: `src/cortexroute/dashboard/design.py` (`THEMES`, `theme_css`, `page_header`, `section_header`, `metric_card`, `status_pill`, `evidence_label`, `routing_explanation`, `flow_diagram`, `apply_chart_theme`, `render_chart`).
- Streamlit base config: `.streamlit/config.toml`.
- Dashboard app: `src/cortexroute/dashboard/app.py` uses shared design primitives.

## Light/dark themes
- Theme toggle in sidebar; theme persisted via `st.session_state.theme` and `st.query_params["theme"]` (read on load).
- Centralized color tokens for backgrounds, surfaces, text, muted, borders, controls, status, code, tables, charts.
- Plotly charts themed via `apply_chart_theme`/`render_chart` with theme-aware template, colors, grid, and hover.

## Root cause of previous theme inconsistencies
- Prior UI used scattered inline styles and inconsistent theme handling for controls/tables/charts/alerts.
- Fix: centralized design tokens, shared CSS variables, theme-aware component helpers, and Plotly theme application.

## Accessibility and representative contrast
- Representative contrast checks (not full WCAG audit): text/background, text/surface, muted/surface, accent text/accent meet target thresholds in tests (`tests/unit/test_dashboard_design.py`).
- Routing explanation preserves original decision information and escapes HTML.
- No full WCAG compliance claimed.

## Validation
- Automated: `uv sync --locked --all-extras --dev`, `ruff format --check .`, `ruff check .`, `mypy src tests`, `pytest --cov=cortexroute --cov-branch --cov-report=term-missing --cov-report=xml -q`, `uv lock --check`, `uv build`, `uv audit --locked`, `git diff --check`.
- E2E (API/service-level, headless startup): backend health, models, route, execute, fallback exhaustion, fallback recovery (service-level), history, analytics, ML status, benchmark run/artifacts, dashboard HTTP 200 startup.
- Browser visual QA: not performed in this CLI environment; user previously inspected and approved light/dark UI.

## Limitations
- No full browser visual/accessibility audit in this run.
- Simulation mode only; general live provider execution disabled.
- Stage 4B empirical research pending; Stage 13 adaptive routing deferred.
- Synthetic/dev ML metrics are not empirical routing accuracy.
