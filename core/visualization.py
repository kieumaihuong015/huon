"""Visualization helpers — Plotly charts with Bakery Pastel palettes."""
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# ── Bakery Color System ──────────────────────────────────────────
BAKERY_COLORS = {
    "rose": "#E8B7C4",
    "rose_light": "#F2D0D9",
    "rose_dark": "#D4A0AE",
    "cream": "#F7EFE7",
    "cream_white": "#FFF8F2",
    "caramel": "#B58B67",
    "caramel_light": "#D4A97A",
    "caramel_dark": "#8B6543",
    "olive": "#A8A06A",
    "olive_light": "#C4BC7E",
    "olive_dark": "#8C8450",
    "peach": "#F0B8A0",
    "peach_light": "#F5D0B8",
    "mocha": "#8B6F5E",
    "mocha_light": "#A08876",
    "nude": "#D4C4B0",
    "text": "#3D2B1F",
    "text_secondary": "#6B5040",
    "text_muted": "#9B8B7A",
}

# ── 5 Palettes (mỗi biểu đồ dùng palette khác nhau) ────────────
PALETTES = {
    "rose_cream": ["#E8B7C4", "#F2D0D9", "#FFF0F5", "#D4A0AE", "#C48FA0"],
    "olive_beige": ["#A8A06A", "#C4BC7E", "#E8E0C8", "#8C8450", "#6B6838"],
    "caramel_milk": ["#B58B67", "#D4A97A", "#F7EFE7", "#8B6543", "#A07850"],
    "peach_butter": ["#F0B8A0", "#F5D0B8", "#FFF5E6", "#E09878", "#D08060"],
    "mocha_nude": ["#8B6F5E", "#A08876", "#D4C4B0", "#6B5040", "#B8A090"],
}

# Gradient color scales for heatmaps / continuous data
COLORSCALES = {
    "rose": [[0, "#FFF0F5"], [0.5, "#E8B7C4"], [1, "#D4A0AE"]],
    "olive": [[0, "#E8E0C8"], [0.5, "#A8A06A"], [1, "#6B6838"]],
    "caramel": [[0, "#F7EFE7"], [0.5, "#B58B67"], [1, "#8B6543"]],
    "peach": [[0, "#FFF5E6"], [0.5, "#F0B8A0"], [1, "#D08060"]],
    "mocha": [[0, "#D4C4B0"], [0.5, "#8B6F5E"], [1, "#6B5040"]],
}


def create_layout(title: str = "", height: int = 450, **kwargs) -> dict:
    """Create base Plotly layout with Bakery Pastel theme."""
    layout = dict(
        title=dict(
            text=title,
            font=dict(
                family="Playfair Display, serif",
                size=16,
                color=BAKERY_COLORS["text"],
            ),
            x=0.02,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Be Vietnam Pro, sans-serif",
            color=BAKERY_COLORS["text_secondary"],
            size=12,
        ),
        height=height,
        margin=dict(l=50, r=30, t=60, b=50),
        xaxis=dict(
            gridcolor="rgba(181,139,103,0.1)",
            zerolinecolor="rgba(181,139,103,0.15)",
            title_font=dict(size=12, color=BAKERY_COLORS["text_muted"]),
        ),
        yaxis=dict(
            gridcolor="rgba(181,139,103,0.1)",
            zerolinecolor="rgba(181,139,103,0.15)",
            title_font=dict(size=12, color=BAKERY_COLORS["text_muted"]),
        ),
        legend=dict(
            font=dict(size=11, color=BAKERY_COLORS["text_secondary"]),
            bgcolor="rgba(247,239,231,0.5)",
            bordercolor="rgba(232,183,196,0.3)",
            borderwidth=1,
        ),
        hoverlabel=dict(
            bgcolor=BAKERY_COLORS["cream"],
            font_size=12,
            font_family="Be Vietnam Pro",
            font_color=BAKERY_COLORS["text"],
            bordercolor=BAKERY_COLORS["rose"],
        ),
    )
    layout.update(kwargs)
    return layout


# ── Chart Helpers ────────────────────────────────────────────────

def bar_chart(x, y, names=None, title="", palette="rose_cream",
              orientation="v", barmode="group", height=450, text_auto=True):
    """Create a styled bar chart."""
    colors = PALETTES.get(palette, PALETTES["rose_cream"])
    fig = go.Figure()

    if isinstance(y, dict):
        for i, (name, values) in enumerate(y.items()):
            fig.add_trace(go.Bar(
                x=x if orientation == "v" else values,
                y=values if orientation == "v" else x,
                name=name,
                marker_color=colors[i % len(colors)],
                text=[f"{v:.1f}" for v in values] if text_auto else None,
                textposition="outside" if orientation == "v" else "auto",
                orientation=orientation,
            ))
    else:
        fig.add_trace(go.Bar(
            x=x if orientation == "v" else y,
            y=y if orientation == "v" else x,
            marker_color=[colors[i % len(colors)] for i in range(len(x))],
            text=[f"{v:.1f}" for v in y] if text_auto else None,
            textposition="outside" if orientation == "v" else "auto",
            orientation=orientation,
            name=names or "",
        ))

    fig.update_layout(**create_layout(title, height, barmode=barmode))
    return fig


def line_chart(x, y, names=None, title="", palette="caramel_milk",
               height=450, fill=False, markers=True):
    """Create a styled line chart."""
    colors = PALETTES.get(palette, PALETTES["caramel_milk"])
    fig = go.Figure()

    if isinstance(y, dict):
        for i, (name, values) in enumerate(y.items()):
            fig.add_trace(go.Scatter(
                x=x, y=values, name=name, mode="lines+markers" if markers else "lines",
                line=dict(color=colors[i % len(colors)], width=2.5),
                marker=dict(size=7, color=colors[i % len(colors)]),
                fill="tozeroy" if fill else None,
            ))
    else:
        fig.add_trace(go.Scatter(
            x=x, y=y, name=names or "", mode="lines+markers" if markers else "lines",
            line=dict(color=colors[0], width=2.5),
            marker=dict(size=7, color=colors[0]),
            fill="tozeroy" if fill else None,
        ))

    fig.update_layout(**create_layout(title, height))
    return fig


def area_chart(x, y_dict, title="", palette="peach_butter", height=450):
    """Create a stacked area chart."""
    colors = PALETTES.get(palette, PALETTES["peach_butter"])
    fig = go.Figure()
    for i, (name, values) in enumerate(y_dict.items()):
        fig.add_trace(go.Scatter(
            x=x, y=values, name=name,
            mode="lines", stackgroup="one",
            line=dict(width=0.5, color=colors[i % len(colors)]),
            fillcolor=colors[i % len(colors)],
        ))
    fig.update_layout(**create_layout(title, height))
    return fig


def pie_chart(labels, values, title="", palette="rose_cream", height=400, hole=0.4):
    """Create a styled donut/pie chart."""
    colors = PALETTES.get(palette, PALETTES["rose_cream"])
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors[:len(labels)], line=dict(color="white", width=2)),
        hole=hole,
        textinfo="percent+label",
        textfont=dict(size=11, family="Be Vietnam Pro"),
        hovertemplate="<b>%{label}</b><br>Giá trị: %{value:.1f}<br>Tỷ lệ: %{percent}<extra></extra>",
    ))
    fig.update_layout(**create_layout(title, height, showlegend=True))
    return fig


def radar_chart(categories, values_dict, title="", palette="olive_beige", height=450):
    """Create a radar/spider chart for multi-criteria comparison."""
    colors = PALETTES.get(palette, PALETTES["olive_beige"])
    fig = go.Figure()
    for i, (name, values) in enumerate(values_dict.items()):
        vals = list(values) + [values[0]]  # Close the shape
        cats = list(categories) + [categories[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats, name=name,
            fill="toself",
            fillcolor=f"rgba({_hex_to_rgb(colors[i % len(colors)])}, 0.15)",
            line=dict(color=colors[i % len(colors)], width=2),
            marker=dict(size=5),
        ))
    fig.update_layout(**create_layout(title, height))
    fig.update_polars(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(gridcolor="rgba(181,139,103,0.15)", linecolor="rgba(181,139,103,0.2)"),
        angularaxis=dict(gridcolor="rgba(181,139,103,0.15)", linecolor="rgba(181,139,103,0.2)"),
    )
    return fig


def heatmap_chart(z, x_labels, y_labels, title="", colorscale="rose", height=450):
    """Create a styled heatmap."""
    cs = COLORSCALES.get(colorscale, COLORSCALES["rose"])
    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=cs,
        text=np.round(z, 2) if isinstance(z, np.ndarray) else z,
        texttemplate="%{text:.2f}",
        textfont=dict(size=10, color=BAKERY_COLORS["text"]),
        hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>Giá trị: %{z:.3f}<extra></extra>",
        colorbar=dict(
            title=dict(font=dict(size=11, color=BAKERY_COLORS["text_muted"])),
            tickfont=dict(size=10, color=BAKERY_COLORS["text_muted"]),
        ),
    ))
    fig.update_layout(**create_layout(title, height))
    return fig


def scatter_chart(x, y, text=None, size=None, color=None, title="",
                  palette="peach_butter", height=450, x_title="", y_title=""):
    """Create a styled scatter/bubble chart."""
    colors = PALETTES.get(palette, PALETTES["peach_butter"])
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers+text",
        text=text,
        textposition="top center",
        textfont=dict(size=10, color=BAKERY_COLORS["text_secondary"]),
        marker=dict(
            size=size if size is not None else 12,
            color=color if color is not None else colors[0],
            line=dict(width=1, color="white"),
            opacity=0.85,
        ),
        hovertemplate="<b>%{text}</b><br>X: %{x:.2f}<br>Y: %{y:.2f}<extra></extra>",
    ))
    layout = create_layout(title, height)
    if x_title:
        layout["xaxis"]["title"] = x_title
    if y_title:
        layout["yaxis"]["title"] = y_title
    fig.update_layout(**layout)
    return fig


def treemap_chart(labels, parents, values, title="", palette="caramel_milk", height=450):
    """Create a styled treemap chart."""
    colors = PALETTES.get(palette, PALETTES["caramel_milk"])
    n = len(labels)
    marker_colors = [colors[i % len(colors)] if parents[i] != "" else BAKERY_COLORS["cream"] for i in range(n)]
    fig = go.Figure(go.Treemap(
        labels=labels, parents=parents, values=values,
        marker=dict(colors=marker_colors, line=dict(width=2, color="white")),
        textfont=dict(family="Be Vietnam Pro", size=12),
        hovertemplate="<b>%{label}</b><br>Giá trị: %{value:.1f}<extra></extra>",
    ))
    fig.update_layout(**create_layout(title, height, margin=dict(l=10, r=10, t=50, b=10)))
    return fig


def gauge_chart(value, title="", max_val=100, palette="rose_cream", height=300):
    """Create a styled gauge chart."""
    colors = PALETTES.get(palette, PALETTES["rose_cream"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title=dict(text=title, font=dict(family="Playfair Display", size=14, color=BAKERY_COLORS["text"])),
        number=dict(font=dict(family="Be Vietnam Pro", size=28, color=BAKERY_COLORS["caramel_dark"])),
        gauge=dict(
            axis=dict(range=[0, max_val], tickfont=dict(size=10, color=BAKERY_COLORS["text_muted"])),
            bar=dict(color=colors[0]),
            bgcolor="rgba(247,239,231,0.5)",
            borderwidth=1,
            bordercolor=BAKERY_COLORS["rose_light"],
            steps=[
                dict(range=[0, max_val * 0.33], color=colors[2] if len(colors) > 2 else colors[0]),
                dict(range=[max_val * 0.33, max_val * 0.66], color=colors[1] if len(colors) > 1 else colors[0]),
                dict(range=[max_val * 0.66, max_val], color=colors[0]),
            ],
        ),
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=30, r=30, t=50, b=20))
    return fig


def waterfall_chart(categories, values, title="", palette="caramel_milk", height=450):
    """Create a styled waterfall chart."""
    colors = PALETTES.get(palette, PALETTES["caramel_milk"])
    measure = ["relative"] * (len(values) - 1) + ["total"]
    fig = go.Figure(go.Waterfall(
        x=categories, y=values, measure=measure,
        connector=dict(line=dict(color=BAKERY_COLORS["nude"], width=1)),
        increasing=dict(marker=dict(color=colors[0])),
        decreasing=dict(marker=dict(color=colors[3] if len(colors) > 3 else colors[1])),
        totals=dict(marker=dict(color=colors[1])),
        texttemplate="%{y:.1f}",
        textposition="outside",
        textfont=dict(size=10, color=BAKERY_COLORS["text_secondary"]),
    ))
    fig.update_layout(**create_layout(title, height))
    return fig


# ── Helper ───────────────────────────────────────────────────────
def _hex_to_rgb(hex_color: str) -> str:
    """Convert hex to 'r,g,b' string for rgba()."""
    hex_color = hex_color.lstrip("#")
    return f"{int(hex_color[0:2], 16)},{int(hex_color[2:4], 16)},{int(hex_color[4:6], 16)}"
