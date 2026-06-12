"""Module 3 — Ra quyết định Đa tiêu chí (MCDM) — Phương pháp WSM."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from core.data_loader import load_sectors
from core.visualization import (
    BAKERY_COLORS, PALETTES, COLORSCALES, create_layout,
    bar_chart, radar_chart, heatmap_chart,
)
from core.ai_agent import render_ai_panel


def run():
    st.markdown("# 🧁 Module 3 — Ra Quyết Định Đa Tiêu Chí (MCDM-WSM)")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Xếp hạng ưu tiên 10 ngành kinh tế theo 7 tiêu chí — "
        "Phương pháp Tổng trọng số (WSM)</p>",
        unsafe_allow_html=True,
    )

    sectors = load_sectors()

    # ── Sidebar Controls ─────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số MCDM")
    preset = st.sidebar.radio("Kịch bản trọng số", [
        "🎛️ Tùy chỉnh", "📈 Tăng trưởng", "🤝 Bao trùm"
    ], key="m3_preset")

    presets = {
        "📈 Tăng trưởng": [0.30, 0.25, 0.05, 0.30, 0.05, 0.05, 0.00],
        "🤝 Bao trùm": [0.05, 0.05, 0.30, 0.00, 0.30, 0.00, 0.30],
    }

    criteria_names = ["Tăng trưởng", "Năng suất", "Lan tỏa", "Xuất khẩu", "Việc làm", "AI Ready", "Rủi ro TĐH"]
    criteria_cols = [
        "growth_rate_2024_pct", "gdp_share_2024_pct", "spillover_coef_0_1",
        "export_billion_USD", "labor_million", "ai_readiness_0_100", "automation_risk_pct"
    ]
    criteria_types = ["benefit"] * 6 + ["cost"]

    if preset == "🎛️ Tùy chỉnh":
        weights = []
        for i, name in enumerate(criteria_names):
            w = st.sidebar.slider(f"w: {name}", 0.0, 0.5, [0.15, 0.15, 0.20, 0.15, 0.10, 0.20, 0.05][i], 0.01, key=f"m3_w{i}")
            weights.append(w)
    else:
        weights = presets[preset]

    # Normalize weights
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights] if w_sum > 0 else [1/7]*7

    # ── Build decision matrix ────────────────────────────────────
    raw = sectors[criteria_cols].values.astype(float)
    n_alt, n_crit = raw.shape

    # Min-Max normalization
    norm = np.zeros_like(raw)
    for j in range(n_crit):
        col = raw[:, j]
        mn, mx = col.min(), col.max()
        if mx - mn == 0:
            norm[:, j] = 0.5
        elif criteria_types[j] == "benefit":
            norm[:, j] = (col - mn) / (mx - mn)
        else:
            norm[:, j] = (mx - col) / (mx - mn)

    # WSM scores
    w_arr = np.array(weights)
    scores = norm @ w_arr
    rank_idx = np.argsort(-scores)

    result_df = pd.DataFrame({
        "Hạng": range(1, n_alt + 1),
        "Ngành": sectors["sector_name_vi"].values[rank_idx],
        "Điểm WSM": np.round(scores[rank_idx], 4),
    })

    # ── Metrics ──────────────────────────────────────────────────
    top3 = result_df.head(3)
    cols = st.columns(3)
    medals = ["🥇", "🥈", "🥉"]
    for i, col in enumerate(cols):
        with col:
            st.metric(f"{medals[i]} {top3.iloc[i]['Ngành']}", f"{top3.iloc[i]['Điểm WSM']:.4f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏆 Xếp Hạng", "🕸️ Radar Top 3", "🗺️ Heatmap", "📊 Parallel Coordinates"
    ])

    with tab1:
        st.markdown("### Xếp hạng ưu tiên ngành")
        fig = bar_chart(
            result_df["Ngành"].tolist(), result_df["Điểm WSM"].tolist(),
            title="Điểm WSM theo ngành", palette="mocha_nude",
            orientation="h",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(result_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Radar — So sánh Top 3 ngành")
        top3_indices = rank_idx[:3]
        radar_data = {}
        for idx in top3_indices:
            name = sectors["sector_name_vi"].values[idx]
            radar_data[name] = norm[idx].tolist()
        fig = radar_chart(criteria_names, radar_data, title="Top 3 ngành — Đa tiêu chí", palette="rose_cream")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Heatmap ma trận chuẩn hóa")
        fig = heatmap_chart(
            norm[rank_idx],
            criteria_names,
            sectors["sector_name_vi"].values[rank_idx].tolist(),
            title="Ma trận chuẩn hóa Min-Max",
            colorscale="caramel",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Parallel Coordinates — Top 5 ngành")
        top5_idx = rank_idx[:5]
        pc_df = pd.DataFrame(norm[top5_idx], columns=criteria_names)
        pc_df["Ngành"] = sectors["sector_name_vi"].values[top5_idx]
        pc_df["Điểm"] = scores[top5_idx]

        colors_pc = PALETTES["olive_beige"]
        dims = [dict(label=c, values=pc_df[c]) for c in criteria_names]
        fig = go.Figure(go.Parcoords(
            line=dict(
                color=pc_df["Điểm"],
                colorscale=COLORSCALES["olive"],
                showscale=True,
                colorbar=dict(title="WSM"),
            ),
            dimensions=dims,
        ))
        fig.update_layout(**create_layout("Parallel Coordinates — Top 5", 500))
        st.plotly_chart(fig, use_container_width=True)

    # ── AI Panel ─────────────────────────────────────────────────
    render_ai_panel(
        "mod03",
        f"Top 3 ngành: {', '.join(top3['Ngành'].tolist())}\n"
        f"Trọng số: {', '.join(f'{n}={w:.2f}' for n, w in zip(criteria_names, weights))}\n"
        f"Kịch bản: {preset}",
    )
