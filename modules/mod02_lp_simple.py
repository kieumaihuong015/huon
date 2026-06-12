"""Module 2 — Quy hoạch Tuyến tính (LP) phân bổ ngân sách chuyển đổi số."""
import streamlit as st
import numpy as np
import pandas as pd
import pulp

from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    bar_chart, line_chart, gauge_chart,
)
from core.ai_agent import render_ai_panel


def run():
    st.markdown("# 🧁 Module 2 — Quy Hoạch Tuyến Tính Đơn Giản")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Tối ưu hóa phân bổ ngân sách chuyển đổi số quốc gia — "
        "4 hạng mục: Hạ tầng số, AI&Dữ liệu, Nhân lực số, R&D</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar Controls ─────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số LP")
    budget = st.sidebar.number_input("Ngân sách tổng (nghìn tỷ VND)", 50, 200, 100, 5, key="m2_budget")
    min_x1 = st.sidebar.number_input("Sàn Hạ tầng số", 0, 50, 25, 1, key="m2_x1")
    min_x2 = st.sidebar.number_input("Sàn AI & Dữ liệu", 0, 50, 15, 1, key="m2_x2")
    min_x3 = st.sidebar.number_input("Sàn Nhân lực số", 0, 50, 20, 1, key="m2_x3")
    min_x4 = st.sidebar.number_input("Sàn R&D", 0, 50, 10, 1, key="m2_x4")

    # ── Coefficients ─────────────────────────────────────────────
    c = [0.85, 1.20, 0.95, 1.35]
    labels = ["Hạ tầng số", "AI & Dữ liệu", "Nhân lực số", "R&D"]
    mins = [min_x1, min_x2, min_x3, min_x4]

    # ── Solve LP ─────────────────────────────────────────────────
    def solve_lp(B):
        prob = pulp.LpProblem("Digital_Budget", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(4)]
        prob += pulp.lpSum(c[i] * x[i] for i in range(4)), "Z"
        prob += pulp.lpSum(x) <= B, "Budget"
        for i in range(4):
            prob += x[i] >= mins[i], f"Min_{labels[i]}"
        prob += x[1] + x[3] >= 0.35 * pulp.lpSum(x), "Tech_Strategy"
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if prob.status == 1:
            vals = [pulp.value(xi) for xi in x]
            obj = pulp.value(prob.objective)
            shadow = prob.constraints["Budget"].pi if prob.constraints["Budget"].pi else 0
            slacks = {name: prob.constraints[name].slack for name in prob.constraints}
            return vals, obj, shadow, slacks
        return None, None, None, None

    vals, obj, shadow, slacks = solve_lp(budget)

    # ── Metrics Row ──────────────────────────────────────────────
    if vals:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Z* (Giá trị tối ưu)", f"{obj:.2f}")
        with col2:
            st.metric("Shadow Price", f"{shadow:.4f}" if shadow else "N/A")
        with col3:
            total_alloc = sum(vals)
            st.metric("Ngân sách sử dụng", f"{total_alloc:.1f}/{budget}")
        with col4:
            tech_pct = (vals[1] + vals[3]) / total_alloc * 100 if total_alloc > 0 else 0
            st.metric("% Công nghệ", f"{tech_pct:.1f}%")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 Phân Bổ Tối Ưu", "📈 Độ Nhạy Z*(B)", "📋 Shadow Prices"
    ])

    with tab1:
        if vals:
            st.markdown("### Kết quả phân bổ tối ưu")

            # Bar chart
            fig = bar_chart(labels, vals, title="Phân bổ ngân sách tối ưu (nghìn tỷ VND)", palette="rose_cream")
            st.plotly_chart(fig, use_container_width=True)

            # Gauge chart
            col_a, col_b = st.columns(2)
            with col_a:
                committed = sum(mins)
                fig_g = gauge_chart(
                    committed, title="Cam kết tối thiểu", max_val=budget, palette="caramel_milk"
                )
                st.plotly_chart(fig_g, use_container_width=True)
            with col_b:
                fig_g2 = gauge_chart(
                    tech_pct, title="Tỷ lệ Công nghệ Chiến lược (%)", max_val=100, palette="olive_beige"
                )
                st.plotly_chart(fig_g2, use_container_width=True)

            # Detail table
            detail_df = pd.DataFrame({
                "Hạng mục": labels,
                "Hệ số c": c,
                "Sàn tối thiểu": mins,
                "Phân bổ tối ưu": [round(v, 2) for v in vals],
                "Tỷ lệ (%)": [round(v / sum(vals) * 100, 1) for v in vals],
            })
            st.dataframe(detail_df, use_container_width=True, hide_index=True)
        else:
            st.error("❌ Bài toán không có nghiệm khả thi. Hãy kiểm tra lại các ràng buộc.")

    with tab2:
        st.markdown("### Đường cong Z*(B) — Phân tích độ nhạy")
        b_range = list(range(70, 155, 5))
        z_vals = []
        for b in b_range:
            _, z, _, _ = solve_lp(b)
            z_vals.append(z if z else 0)

        fig = line_chart(
            b_range, z_vals,
            title="Z* theo ngân sách B (nghìn tỷ VND)",
            palette="olive_beige", fill=True,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Highlight current budget
        if obj:
            st.info(f"🧁 Tại B = {budget}: Z* = {obj:.2f}")

    with tab3:
        st.markdown("### Shadow Prices & Slack")
        if slacks:
            # Re-solve to get proper shadow prices
            prob2 = pulp.LpProblem("LP2", pulp.LpMaximize)
            x2 = [pulp.LpVariable(f"x{i+1}", lowBound=0) for i in range(4)]
            prob2 += pulp.lpSum(c[i] * x2[i] for i in range(4))
            prob2 += pulp.lpSum(x2) <= budget, "Budget"
            for i in range(4):
                prob2 += x2[i] >= mins[i], f"Min_{labels[i]}"
            prob2 += x2[1] + x2[3] >= 0.35 * pulp.lpSum(x2), "Tech_Strategy"
            prob2.solve(pulp.PULP_CBC_CMD(msg=0))

            rows = []
            for name, con in prob2.constraints.items():
                rows.append({
                    "Ràng buộc": name,
                    "Shadow Price (π)": round(con.pi, 4) if con.pi else 0,
                    "Slack": round(con.slack, 4) if con.slack is not None else 0,
                    "Trạng thái": "🔴 Active" if abs(con.slack) < 0.001 else "🟢 Slack",
                })

            sp_df = pd.DataFrame(rows)
            st.dataframe(sp_df, use_container_width=True, hide_index=True)

            st.markdown(
                "<div class='ai-box'>"
                "💡 <b>Shadow Price</b> cho biết giá trị biên của việc nới lỏng ràng buộc thêm 1 đơn vị. "
                "Ràng buộc có Shadow Price cao là ràng buộc đáng được xem xét nới lỏng nhất."
                "</div>",
                unsafe_allow_html=True,
            )

    # ── AI Panel ─────────────────────────────────────────────────
    if vals:
        render_ai_panel(
            "mod02",
            f"Z* = {obj:.2f} tại B = {budget}\n"
            f"Phân bổ: {', '.join(f'{l}={v:.1f}' for l, v in zip(labels, vals))}\n"
            f"Shadow Price Budget: {shadow:.4f}\n"
            f"Tỷ lệ công nghệ chiến lược: {tech_pct:.1f}%",
        )
