"""Module 4 — Quy hoạch Tuyến tính Đa Vùng — Phân bổ ngân sách 6 vùng."""
import streamlit as st
import numpy as np
import pandas as pd
import pulp

from core.data_loader import load_regions
from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    bar_chart, treemap_chart, heatmap_chart,
)
from core.ai_agent import render_ai_panel
import plotly.graph_objects as go


def run():
    st.markdown("# 🧁 Module 4 — Quy Hoạch Tuyến Tính Đa Vùng")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Phân bổ ngân sách phát triển kinh tế số cho 6 vùng kinh tế — "
        "Có ràng buộc công bằng vùng miền</p>",
        unsafe_allow_html=True,
    )

    regions = load_regions()
    n = len(regions)
    region_names = regions["region_name_vi"].tolist()
    growth = regions["grdp_growth_pct"].values / 100.0

    # ── Sidebar Controls ─────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số LP Đa Vùng")
    budget = st.sidebar.number_input("Ngân sách tổng (nghìn tỷ)", 80, 300, 150, 10, key="m4_budget")
    min_alloc = st.sidebar.number_input("Sàn mỗi vùng", 5, 40, 10, 1, key="m4_min")
    max_alloc = st.sidebar.number_input("Trần mỗi vùng", 20, 80, 40, 5, key="m4_max")
    fairness = st.sidebar.checkbox("Bật ràng buộc công bằng", value=True, key="m4_fairness")
    max_gap = st.sidebar.slider("Khoảng cách max cho phép", 5, 30, 15, 1, key="m4_gap")
    boost_tn = st.sidebar.checkbox("Ưu tiên Tây Nguyên ×1.5 sàn", value=False, key="m4_boost")

    # ── Solve LP ─────────────────────────────────────────────────
    def solve_region_lp(B, use_fairness=True, gap=15, boost=False):
        prob = pulp.LpProblem("Region_Alloc", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x_{i}", lowBound=0) for i in range(n)]

        # Objective: max Σ g_v * x_v
        prob += pulp.lpSum(growth[i] * x[i] for i in range(n)), "Growth_Obj"

        # Budget
        prob += pulp.lpSum(x) <= B, "Budget"

        # Min/Max per region
        for i in range(n):
            mn = min_alloc * 1.5 if (boost and i == 3) else min_alloc  # Tây Nguyên index=3
            prob += x[i] >= mn, f"Min_{i}"
            prob += x[i] <= max_alloc, f"Max_{i}"

        # Fairness
        if use_fairness:
            M = pulp.LpVariable("M_max", lowBound=0)
            m = pulp.LpVariable("m_min", lowBound=0)
            for i in range(n):
                prob += x[i] <= M, f"Ceil_{i}"
                prob += x[i] >= m, f"Floor_{i}"
            prob += M - m <= gap, "Fairness_Gap"

        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if prob.status == 1:
            vals = [pulp.value(xi) for xi in x]
            obj = pulp.value(prob.objective)
            return vals, obj
        return None, None

    vals_fair, obj_fair = solve_region_lp(budget, fairness, max_gap, boost_tn)
    vals_no_fair, obj_no_fair = solve_region_lp(budget, False, max_gap, boost_tn)

    # ── Metrics ──────────────────────────────────────────────────
    if vals_fair:
        cols = st.columns(4)
        with cols[0]:
            st.metric("Z* (Growth Gain)", f"{obj_fair:.4f}")
        with cols[1]:
            gap_actual = max(vals_fair) - min(vals_fair)
            st.metric("Khoảng cách Max-Min", f"{gap_actual:.1f}")
        with cols[2]:
            st.metric("Ngân sách sử dụng", f"{sum(vals_fair):.1f}/{budget}")
        with cols[3]:
            if obj_no_fair and obj_no_fair > 0:
                pof = (1 - obj_fair / obj_no_fair) * 100
                st.metric("Price of Fairness", f"{pof:.2f}%")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Kết Quả & Treemap", "⚖️ So Sánh Fairness", "🗺️ Heatmap Đa Tiêu Chí"
    ])

    with tab1:
        if vals_fair:
            st.markdown("### Phân bổ ngân sách tối ưu theo vùng")

            # Treemap
            treemap_labels = ["Tổng"] + region_names
            treemap_parents = [""] + ["Tổng"] * n
            treemap_values = [0] + [round(v, 1) for v in vals_fair]
            fig = treemap_chart(
                treemap_labels, treemap_parents, treemap_values,
                title="Treemap phân bổ ngân sách (nghìn tỷ VND)", palette="peach_butter",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Detail table
            detail_df = pd.DataFrame({
                "Vùng": region_names,
                "Tăng trưởng g (%)": (growth * 100).round(2),
                "Phân bổ (nghìn tỷ)": [round(v, 2) for v in vals_fair],
                "Tỷ lệ (%)": [round(v / sum(vals_fair) * 100, 1) for v in vals_fair],
                "Đóng góp Z": [round(growth[i] * vals_fair[i], 4) for i in range(n)],
            })
            st.dataframe(detail_df, use_container_width=True, hide_index=True)
        else:
            st.error("❌ Bài toán không có nghiệm khả thi.")

    with tab2:
        if vals_fair and vals_no_fair:
            st.markdown("### So sánh: Fairness ON vs OFF")

            fig = bar_chart(
                region_names,
                {"Fairness ON": vals_fair, "Không Fairness": vals_no_fair},
                title="Phân bổ ngân sách — So sánh 2 kịch bản",
                palette="olive_beige", barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Price of Fairness
            if obj_no_fair and obj_no_fair > 0:
                pof = (1 - obj_fair / obj_no_fair) * 100
                st.markdown(
                    f"<div class='ai-box'>"
                    f"💡 <b>Price of Fairness</b>: Z*(fairness) = {obj_fair:.4f} vs "
                    f"Z*(no fairness) = {obj_no_fair:.4f}<br>"
                    f"→ Chi phí công bằng = <b>{pof:.2f}%</b> hiệu quả bị giảm để đảm bảo "
                    f"khoảng cách giữa các vùng ≤ {max_gap} nghìn tỷ."
                    f"</div>",
                    unsafe_allow_html=True,
                )

            comp_df = pd.DataFrame({
                "Vùng": region_names,
                "Fairness ON": [round(v, 2) for v in vals_fair],
                "Fairness OFF": [round(v, 2) for v in vals_no_fair],
                "Chênh lệch": [round(vals_fair[i] - vals_no_fair[i], 2) for i in range(n)],
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("### Heatmap chỉ số đa tiêu chí 6 vùng")
        criteria_cols = ["grdp_growth_pct", "digital_index_0_100", "ai_readiness_0_100",
                         "trained_labor_pct", "rd_intensity_pct", "internet_penetration_pct"]
        criteria_labels = ["GRDP Growth", "Digital Index", "AI Readiness",
                           "LĐ đào tạo", "R&D", "Internet"]

        available_cols = [c for c in criteria_cols if c in regions.columns]
        available_labels = [criteria_labels[i] for i, c in enumerate(criteria_cols) if c in regions.columns]

        if available_cols:
            hm_data = regions[available_cols].values.astype(float)
            fig = heatmap_chart(
                hm_data, available_labels, region_names,
                title="Ma trận chỉ số phát triển theo vùng", colorscale="caramel",
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── AI Panel ─────────────────────────────────────────────────
    if vals_fair:
        render_ai_panel(
            "mod04",
            f"Z* = {obj_fair:.4f}, Budget = {budget}\n"
            f"Phân bổ: {', '.join(f'{r}={v:.1f}' for r, v in zip(region_names, vals_fair))}\n"
            f"Fairness: {'ON' if fairness else 'OFF'}, Gap max = {max_gap}\n"
            f"Price of Fairness: {(1-obj_fair/obj_no_fair)*100:.2f}%" if obj_no_fair else "",
        )
