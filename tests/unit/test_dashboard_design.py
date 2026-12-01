from __future__ import annotations

from html import escape

import plotly.graph_objects as go

from cortexroute.dashboard import design


def _luminance(hex_color: str) -> float:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (0, 2, 4))

    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = channel(r), channel(g), channel(b)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    l1, l2 = _luminance(a), _luminance(b)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_theme_tokens_present() -> None:
    for theme in ("light", "dark"):
        colors = design.THEMES[theme]
        for key in [
            "background",
            "surface",
            "text",
            "muted",
            "accent",
            "border",
            "success",
            "warning",
            "danger",
        ]:
            assert key in colors
            assert colors[key].startswith("#")


def test_representative_contrast_pairs() -> None:
    # Representative pairs; not a full WCAG audit.
    for theme in ("light", "dark"):
        c = design.THEMES[theme]
        assert _contrast(c["text"], c["background"]) >= 4.5
        assert _contrast(c["text"], c["surface"]) >= 4.5
        assert _contrast(c["muted"], c["surface"]) >= 3.0
        assert _contrast(c["accent_text"], c["accent"]) >= 4.5


def test_status_pill_escapes() -> None:
    html = design.status_pill("<script>x</script>", "danger")
    assert "<script>" not in html
    assert escape("<script>x</script>") in html


def test_routing_explanation_preserves_info(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict[str, str] = {}

    def fake_markdown(body: str, unsafe_allow_html: bool = False) -> None:
        captured["body"] = body
        captured["unsafe"] = str(unsafe_allow_html)

    monkeypatch.setattr(design, "st", type("S", (), {"markdown": staticmethod(fake_markdown)}))
    design.routing_explanation("selected=gpt-4; reason=best fit; note")
    body = captured["body"]
    assert "selected" in body and "gpt-4" in body
    assert "reason" in body and "best fit" in body
    assert "note" in body
    assert captured["unsafe"] == "True"


def test_apply_chart_theme() -> None:
    fig = go.Figure(data=[go.Bar(x=["a"], y=[1])])
    themed = design.apply_chart_theme(fig, "dark", height=250)
    assert themed.layout.height == 250
    assert themed.layout.paper_bgcolor == design.THEMES["dark"]["surface"]
    assert themed.layout.font.color == design.THEMES["dark"]["text"]
    themed_light = design.apply_chart_theme(go.Figure(data=[go.Bar(x=["a"], y=[1])]), "light")
    assert themed_light.layout.paper_bgcolor == design.THEMES["light"]["surface"]
