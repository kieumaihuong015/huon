"""Module 5 — MIP Knapsack — Lựa chọn danh mục dự án đầu tư công."""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go

from core.visualization import (
    BAKERY_COLORS, PALETTES, COLORSCALES, create_layout,
    bar_chart, waterfall_chart,
)
from core.ai_agent import render_ai_panel


# ── Project Data ─────────────────────────────────────────────────
PROJECTS = pd.DataFrame({
    "id": [f"P{i}" for i in range(1, 16)],
    "name": [
        "TT Dữ liệu Hòa Lạc", "TT Dữ liệu phía Nam", "5G toàn quốc",
        "VNeID 2.0", "Cổng DV công v3", "Y tế số", "Giáo dục số K-12",
        "AI quốc gia + HPC", "Fintech sandbox", "Logistics thông minh",
        "Nông nghiệp số ĐBSCL", "Đào tạo 50K kỹ sư AI", "KCN bán dẫn BB-BG",
        "An ninh mạng SOC", "Open Data quốc gia",
    ],
    "sector": [
        "Hạ tầng", "Hạ tầng", "Hạ tầng", "CP số", "CP số", "Y tế", "Giáo dục",
        "AI", "Tài chính", "Logistics", "Nông nghiệp", "Nhân lực", "Bán dẫn",
        "An ninh", "Dữ liệu",
    ],
    "cost": [12000, 11500, 18000, 4500, 3200, 5800, 6500, 15000, 2500, 7200, 4800, 8500, 20000, 3800, 1500],
    "benefit": [21500, 20800, 32500, 9200, 6800, 11400, 12200, 28500, 5800, 13800, 8500, 16200, 35000, 7500, 3800],
    "cost_2y": [8500, 7500, 12000, 3500, 2500, 4000, 4500, 9000, 1800, 5000, 3500, 5500, 13000, 2800, 1200],
})

PROBABILITIES = {
    "Hạ tầng": 0.85, "CP số": 0.75, "AI": 0.65, "Bán dẫn": 0.65,
    "Y tế": 0.80, "Giáo dục": 0.80, "Tài chính": 0.80, "Logistics": 0.80,
    "Nông nghiệp": 0.80, "Nhân lực": 0.80, "An ninh": 0.80, "Dữ liệu": 0.80,
}

# Dependencies: P8 needs P12, P13 needs P12
DEPS = [(7, 11), (12, 11)]  # (project_idx, requires_idx) 0-based
# Mutual exclusion: P1 or P2 (not both by default)
EXCLUSIVE = [(0, 1)]


def run():
    st.markdown("# 🧁 Module 5 — MIP Knapsack — Lựa Chọn Dự Án")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Tối ưu lựa chọn danh mục từ 15 dự án đầu tư công chuyển đổi số — "
        "Biến nhị phân 0/1, ràng buộc ngân sách & phụ thuộc</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Knapsack")
    budget_5y = st.sidebar.number_input("Ngân sách 5 năm (tỷ VND)", 40000, 150000, 80000, 5000, key="m5_b5")
    budget_2y = st.sidebar.number_input("Ngân sách năm 1-2 (tỷ VND)", 20000, 80000, 40000, 5000, key="m5_b2")
    force_both = st.sidebar.checkbox("Cho phép cả 2 TT Dữ liệu", value=False, key="m5_both")
    force_p14 = st.sidebar.checkbox("Bắt buộc An ninh mạng (P14)", value=True, key="m5_p14")
    use_expected = st.sidebar.checkbox("Dùng kỳ vọng (p×B)", value=False, key="m5_exp")
    min_proj = st.sidebar.slider("Số dự án tối thiểu", 3, 10, 5, 1, key="m5_minp")
    max_proj = st.sidebar.slider("Số dự án tối đa", 8, 15, 12, 1, key="m5_maxp")

    # ── Solve ────────────────────────────────────────────────────
    prob = pulp.LpProblem("Knapsack", pulp.LpMaximize)
    n = len(PROJECTS)
    y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(n)]

    # Objective
    if use_expected:
        probs = [PROBABILITIES.get(PROJECTS.iloc[i]["sector"], 0.80) for i in range(n)]
        prob += pulp.lpSum(probs[i] * PROJECTS.iloc[i]["benefit"] * y[i] for i in range(n)), "Expected_Benefit"
    else:
        prob += pulp.lpSum(PROJECTS.iloc[i]["benefit"] * y[i] for i in range(n)), "Total_Benefit"

    # C1: Budget 5y
    prob += pulp.lpSum(PROJECTS.iloc[i]["cost"] * y[i] for i in range(n)) <= budget_5y, "Budget_5y"
    # C2: Budget 2y
    prob += pulp.lpSum(PROJECTS.iloc[i]["cost_2y"] * y[i] for i in range(n)) <= budget_2y, "Budget_2y"
    # C3: P1 or P2
    if not force_both:
        prob += y[0] + y[1] <= 1, "Exclusive_DC"
    # C4, C5: Dependencies
    for (proj, req) in DEPS:
        prob += y[proj] <= y[req], f"Dep_{proj}_{req}"
    # C6: At least 1 CP số
    prob += y[3] + y[4] >= 1, "Min_CPSo"
    # C6b: Force P14
    if force_p14:
        prob += y[13] >= 1, "Force_P14"
    # C7: Min/max projects
    prob += pulp.lpSum(y) >= min_proj, "Min_Projects"
    prob += pulp.lpSum(y) <= max_proj, "Max_Projects"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    # ── Results ──────────────────────────────────────────────────
    if prob.status == 1:
        selected = [i for i in range(n) if pulp.value(y[i]) > 0.5]
        rejected = [i for i in range(n) if pulp.value(y[i]) < 0.5]
        total_cost = sum(PROJECTS.iloc[i]["cost"] for i in selected)
        total_benefit = sum(PROJECTS.iloc[i]["benefit"] for i in selected)
        obj_val = pulp.value(prob.objective)

        # Metrics
        cols = st.columns(4)
        with cols[0]:
            st.metric("Số dự án chọn", f"{len(selected)}/{n}")
        with cols[1]:
            st.metric("Tổng chi phí", f"{total_cost:,} tỷ")
        with cols[2]:
            st.metric("Tổng lợi ích NPV", f"{total_benefit:,} tỷ")
        with cols[3]:
            roi = (total_benefit - total_cost) / total_cost * 100 if total_cost > 0 else 0
            st.metric("ROI", f"{roi:.1f}%")
    else:
        st.error("❌ Bài toán không có nghiệm khả thi. Hãy kiểm tra ràng buộc.")
        return

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "✅ Danh Mục", "📊 Waterfall", "🔗 Quan Hệ Dự Án", "📈 ROI Lĩnh Vực"
    ])

    with tab1:
        st.markdown("### Dự án được chọn")
        sel_df = PROJECTS.iloc[selected][["id", "name", "sector", "cost", "benefit"]].copy()
        sel_df["ROI (%)"] = ((sel_df["benefit"] - sel_df["cost"]) / sel_df["cost"] * 100).round(1)
        sel_df.columns = ["ID", "Dự án", "Lĩnh vực", "Chi phí (tỷ)", "Lợi ích NPV (tỷ)", "ROI (%)"]
        st.dataframe(sel_df, use_container_width=True, hide_index=True)

        if rejected:
            st.markdown("### Dự án bị loại")
            rej_df = PROJECTS.iloc[rejected][["id", "name", "sector", "cost", "benefit"]].copy()
            rej_df.columns = ["ID", "Dự án", "Lĩnh vực", "Chi phí (tỷ)", "Lợi ích NPV (tỷ)"]
            st.dataframe(rej_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Waterfall — Lợi ích ròng theo dự án")
        sel_names = [PROJECTS.iloc[i]["name"] for i in selected]
        sel_benefits = [PROJECTS.iloc[i]["benefit"] - PROJECTS.iloc[i]["cost"] for i in selected]
        wf_cats = sel_names + ["Tổng lợi ích ròng"]
        wf_vals = sel_benefits + [sum(sel_benefits)]
        fig = waterfall_chart(wf_cats, wf_vals, title="Lợi ích ròng (NPV - Cost)", palette="caramel_milk")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Network — Quan hệ phụ thuộc dự án")
        # Build network using Plotly
        import math
        n_nodes = n
        angles = [2 * math.pi * i / n_nodes for i in range(n_nodes)]
        node_x = [3 * math.cos(a) for a in angles]
        node_y = [3 * math.sin(a) for a in angles]

        # Edges
        edge_x, edge_y = [], []
        for (p, r) in DEPS:
            edge_x += [node_x[p], node_x[r], None]
            edge_y += [node_y[p], node_y[r], None]
        for (a, b) in EXCLUSIVE:
            edge_x += [node_x[a], node_x[b], None]
            edge_y += [node_y[a], node_y[b], None]

        colors = [BAKERY_COLORS["rose"] if i in selected else BAKERY_COLORS["nude"] for i in range(n)]
        sizes = [25 if i in selected else 15 for i in range(n)]

        fig = go.Figure()
        # Dependency edges (solid)
        dep_x, dep_y = [], []
        for (p, r) in DEPS:
            dep_x += [node_x[p], node_x[r], None]
            dep_y += [node_y[p], node_y[r], None]
        fig.add_trace(go.Scatter(x=dep_x, y=dep_y, mode="lines",
                                 line=dict(color=BAKERY_COLORS["caramel"], width=2),
                                 name="Phụ thuộc", hoverinfo="none"))
        # Exclusion edges (dashed)
        exc_x, exc_y = [], []
        for (a, b) in EXCLUSIVE:
            exc_x += [node_x[a], node_x[b], None]
            exc_y += [node_y[a], node_y[b], None]
        fig.add_trace(go.Scatter(x=exc_x, y=exc_y, mode="lines",
                                 line=dict(color=BAKERY_COLORS["rose_dark"], width=2, dash="dash"),
                                 name="Loại trừ", hoverinfo="none"))
        # Nodes
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y, mode="markers+text",
            marker=dict(size=sizes, color=colors, line=dict(width=2, color="white")),
            text=PROJECTS["id"].tolist(),
            textposition="top center",
            textfont=dict(size=9, color=BAKERY_COLORS["text"]),
            hovertext=[f"{PROJECTS.iloc[i]['id']}: {PROJECTS.iloc[i]['name']}<br>"
                       f"{'✅ Chọn' if i in selected else '❌ Loại'}"
                       for i in range(n)],
            hoverinfo="text",
            name="Dự án",
        ))
        fig.update_layout(**create_layout("Network quan hệ dự án", 500))
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            "<div class='ai-box'>"
            "🔗 <b>Phụ thuộc</b>: P8(AI)→P12(Đào tạo), P13(Bán dẫn)→P12(Đào tạo)<br>"
            "🚫 <b>Loại trừ</b>: P1 ↔ P2 (chỉ chọn 1 trung tâm dữ liệu, trừ khi cho phép cả 2)"
            "</div>",
            unsafe_allow_html=True,
        )

    with tab4:
        st.markdown("### ROI trung bình theo lĩnh vực")
        sector_roi = {}
        for i in selected:
            s = PROJECTS.iloc[i]["sector"]
            c_i = PROJECTS.iloc[i]["cost"]
            b_i = PROJECTS.iloc[i]["benefit"]
            r = (b_i - c_i) / c_i * 100
            sector_roi.setdefault(s, []).append(r)

        sectors_sorted = sorted(sector_roi.keys(), key=lambda s: np.mean(sector_roi[s]), reverse=True)
        roi_means = [np.mean(sector_roi[s]) for s in sectors_sorted]

        fig = bar_chart(
            sectors_sorted, roi_means,
            title="ROI trung bình theo lĩnh vực (%)", palette="mocha_nude",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── AI Panel ─────────────────────────────────────────────────
    render_ai_panel(
        "mod05",
        f"Chọn {len(selected)}/{n} dự án, Tổng cost={total_cost:,}, NPV={total_benefit:,}\n"
        f"ROI = {roi:.1f}%, Budget 5y={budget_5y:,}, 2y={budget_2y:,}\n"
        f"Dự án chọn: {', '.join(PROJECTS.iloc[i]['id'] for i in selected)}",
    )
