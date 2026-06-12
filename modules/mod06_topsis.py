"""Module 6 — TOPSIS — Xếp hạng vùng kinh tế."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.data_loader import load_regions
from core.visualization import (
    BAKERY_COLORS, PALETTES, COLORSCALES, create_layout,
    bar_chart, scatter_chart,
)
from core.ai_agent import render_ai_panel


# ── TOPSIS Criteria ──────────────────────────────────────────────
CRITERIA = [
    ("grdp_per_capita_million_VND", "GRDP/người", "benefit", 0.10),
    ("fdi_registered_billion_USD", "FDI", "benefit", 0.10),
    ("digital_index_0_100", "Digital Index", "benefit", 0.15),
    ("ai_readiness_0_100", "AI Readiness", "benefit", 0.20),
    ("trained_labor_pct", "LĐ đào tạo", "benefit", 0.15),
    ("rd_intensity_pct", "R&D", "benefit", 0.15),
    ("internet_penetration_pct", "Internet", "benefit", 0.05),
    ("gini_coef", "Gini (cost)", "cost", 0.10),
]


def entropy_weights(X: np.ndarray) -> np.ndarray:
    """Calculate objective entropy-based weights."""
    n, m = X.shape
    # Normalize to proportions
    X_pos = X - X.min(axis=0) + 1e-10
    P = X_pos / X_pos.sum(axis=0)
    k = 1.0 / np.log(n)
    E = -k * np.sum(P * np.log(P + 1e-12), axis=0)
    d = 1.0 - E
    w = d / d.sum()
    return w


def topsis(X: np.ndarray, weights: np.ndarray, types: list) -> tuple:
    """Run full TOPSIS procedure, return (C_star, ranks)."""
    n, m = X.shape

    # Step 1: Vector normalization
    norm_factor = np.sqrt((X ** 2).sum(axis=0))
    norm_factor[norm_factor == 0] = 1
    R = X / norm_factor

    # Step 2: Weighted normalized
    V = R * weights

    # Step 3-4: Ideal and Anti-ideal
    A_plus = np.zeros(m)
    A_minus = np.zeros(m)
    for j in range(m):
        if types[j] == "benefit":
            A_plus[j] = V[:, j].max()
            A_minus[j] = V[:, j].min()
        else:
            A_plus[j] = V[:, j].min()
            A_minus[j] = V[:, j].max()

    # Step 5: Distances and C*
    S_plus = np.sqrt(((V - A_plus) ** 2).sum(axis=1))
    S_minus = np.sqrt(((V - A_minus) ** 2).sum(axis=1))
    C_star = S_minus / (S_plus + S_minus + 1e-12)

    ranks = np.argsort(-C_star) + 1  # 1-based rank
    return C_star, ranks


def run():
    st.markdown("# 🧁 Module 6 — TOPSIS — Xếp Hạng Vùng Kinh Tế")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Technique for Order of Preference by Similarity to Ideal Solution — "
        "8 tiêu chí, 6 vùng, 2 bộ trọng số (chuyên gia vs entropy)</p>",
        unsafe_allow_html=True,
    )

    regions = load_regions()
    region_names = regions["region_name_vi"].tolist()

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số TOPSIS")
    weight_mode = st.sidebar.radio("Bộ trọng số", ["Chuyên gia", "Entropy", "Kết hợp 50/50"], key="m6_wmode")

    # Expert weights sliders
    st.sidebar.markdown("#### Trọng số chuyên gia")
    expert_w = []
    for col, name, ctype, default_w in CRITERIA:
        w = st.sidebar.slider(f"w: {name}", 0.0, 0.4, default_w, 0.01, key=f"m6_w_{col}")
        expert_w.append(w)
    expert_w = np.array(expert_w)
    expert_w = expert_w / expert_w.sum()

    # ── Build Decision Matrix ────────────────────────────────────
    cols_available = [c[0] for c in CRITERIA if c[0] in regions.columns]
    criteria_info = [c for c in CRITERIA if c[0] in regions.columns]
    X = regions[cols_available].values.astype(float)
    types = [c[2] for c in criteria_info]
    names = [c[1] for c in criteria_info]

    # Entropy weights
    ent_w = entropy_weights(X)

    # Select weights
    if weight_mode == "Chuyên gia":
        w_used = expert_w[:len(cols_available)]
        w_used = w_used / w_used.sum()
    elif weight_mode == "Entropy":
        w_used = ent_w
    else:
        w_used = 0.5 * expert_w[:len(cols_available)] / expert_w[:len(cols_available)].sum() + 0.5 * ent_w
        w_used = w_used / w_used.sum()

    # Run TOPSIS
    C_star, ranks = topsis(X, w_used, types)

    # Also run with alternative weights for comparison
    if weight_mode == "Chuyên gia":
        C_alt, ranks_alt = topsis(X, ent_w, types)
        alt_label = "Entropy"
    else:
        w_exp = expert_w[:len(cols_available)]
        w_exp = w_exp / w_exp.sum()
        C_alt, ranks_alt = topsis(X, w_exp, types)
        alt_label = "Chuyên gia"

    # ── Metrics ──────────────────────────────────────────────────
    rank_order = np.argsort(-C_star)
    top1 = rank_order[0]
    cols_m = st.columns(3)
    medals = ["🥇", "🥈", "🥉"]
    for i, col in enumerate(cols_m):
        idx = rank_order[i]
        with col:
            st.metric(f"{medals[i]} {region_names[idx]}", f"C* = {C_star[idx]:.4f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🏆 Xếp Hạng & Bubble", "📐 Slope Chart", "📊 Phân Phối Trọng Số"
    ])

    with tab1:
        st.markdown("### Bubble Chart — C* vs GRDP/người")

        # Get GRDP per capita and FDI for bubble chart
        grdp_col = "grdp_per_capita_million_VND" if "grdp_per_capita_million_VND" in regions.columns else None
        fdi_col = "fdi_registered_billion_USD" if "fdi_registered_billion_USD" in regions.columns else None

        if grdp_col and fdi_col:
            grdp = regions[grdp_col].values
            fdi = regions[fdi_col].values
            fdi_size = (fdi / fdi.max() * 40 + 10).tolist()

            fig = go.Figure()
            colors = PALETTES["peach_butter"]
            for i in range(len(region_names)):
                fig.add_trace(go.Scatter(
                    x=[C_star[i]], y=[grdp[i]],
                    mode="markers+text",
                    marker=dict(size=fdi_size[i], color=colors[i % len(colors)],
                                line=dict(width=2, color="white"), opacity=0.85),
                    text=[region_names[i]],
                    textposition="top center",
                    textfont=dict(size=10, color=BAKERY_COLORS["text_secondary"]),
                    name=region_names[i],
                    hovertemplate=f"<b>{region_names[i]}</b><br>C*: {C_star[i]:.4f}<br>"
                                  f"GRDP/người: {grdp[i]:.1f} tr<br>FDI: {fdi[i]:.1f} tỷ USD<extra></extra>",
                ))
            layout = create_layout("C* vs GRDP/người (size = FDI)", 500)
            layout["xaxis"]["title"] = "C* (TOPSIS Score)"
            layout["yaxis"]["title"] = "GRDP/người (triệu VND)"
            fig.update_layout(**layout, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Ranking table
        result_df = pd.DataFrame({
            "Hạng": ranks,
            "Vùng": region_names,
            "C* Score": np.round(C_star, 4),
        }).sort_values("Hạng")
        st.dataframe(result_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown(f"### Slope Chart — {weight_mode} vs {alt_label}")

        fig = go.Figure()
        for i in range(len(region_names)):
            # Line
            fig.add_trace(go.Scatter(
                x=[weight_mode, alt_label],
                y=[ranks[i], ranks_alt[i]],
                mode="lines+markers+text",
                line=dict(color=PALETTES["rose_cream"][i % len(PALETTES["rose_cream"])], width=2),
                marker=dict(size=10),
                text=[f"#{ranks[i]}", f"#{ranks_alt[i]}"],
                textposition="middle right",
                name=region_names[i],
            ))

        layout = create_layout("So sánh xếp hạng — 2 bộ trọng số", 450)
        layout["yaxis"]["autorange"] = "reversed"
        layout["yaxis"]["title"] = "Hạng"
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Phân phối trọng số")

        w_df = pd.DataFrame({
            "Tiêu chí": names,
            "Chuyên gia": np.round(expert_w[:len(names)], 4),
            "Entropy": np.round(ent_w, 4),
            "Đang dùng": np.round(w_used, 4),
        })

        fig = bar_chart(
            names,
            {"Chuyên gia": expert_w[:len(names)].tolist(), "Entropy": ent_w.tolist()},
            title="So sánh 2 bộ trọng số", palette="olive_beige", barmode="group",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(w_df, use_container_width=True, hide_index=True)

    # ── AI Panel ─────────────────────────────────────────────────
    render_ai_panel(
        "mod06",
        f"Top 3: {', '.join(region_names[i] for i in rank_order[:3])}\n"
        f"C* scores: {', '.join(f'{C_star[i]:.4f}' for i in rank_order[:3])}\n"
        f"Weight mode: {weight_mode}",
    )
