"""Module 8 — Tối Ưu Động (NLP) — Max Welfare 2026-2035."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    line_chart, area_chart,
)
from core.ai_agent import render_ai_panel


def run():
    st.markdown("# 🧁 Module 8 — Tối Ưu Động (NLP)")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Tối ưu hóa phúc lợi xã hội 2026-2035: 40 biến quyết định — "
        "SciPy SLSQP + cú sốc kinh tế</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Tối Ưu Động")
    rho = st.sidebar.slider("Hệ số chiết khấu ρ", 0.90, 0.99, 0.97, 0.01, key="m8_rho")
    shock_enabled = st.sidebar.checkbox("Kích hoạt cú sốc", value=True, key="m8_shock")
    shock_year = st.sidebar.slider("Năm cú sốc", 2027, 2034, 2028, 1, key="m8_sy") if shock_enabled else None
    shock_pct = st.sidebar.slider("Cường độ cú sốc (%)", 1, 30, 10, 1, key="m8_sp") if shock_enabled else 0

    # ── Model Parameters ─────────────────────────────────────────
    T = 10
    alpha, beta, gamma, delta, theta = 0.33, 0.42, 0.10, 0.08, 0.07
    delta_K, delta_D, delta_AI = 0.05, 0.12, 0.15
    L_fix = 54.0

    # Initial conditions 2026
    K0, D0, AI0, H0 = 27500.0, 20.3, 86.0, 30.0

    def simulate(I_flat, shock_yr=None, shock_p=0):
        """Simulate 10-year trajectory and return welfare, Y, C arrays."""
        I = I_flat.reshape(4, T)
        I_K, I_D, I_AI, I_H = I[0], I[1], I[2], I[3]

        K, Dv, AIv, Hv = K0, D0, AI0, H0
        # Compute A0 so Y0 ≈ 10000
        A0 = 10000.0 / (K**alpha * L_fix**beta * Dv**gamma * AIv**delta * Hv**theta)
        A = A0

        Y_arr, C_arr = [], []
        welfare = 0.0

        for t in range(T):
            Y = A * K**alpha * L_fix**beta * Dv**gamma * AIv**delta * Hv**theta

            # Apply shock
            year = 2026 + t
            if shock_yr and year == shock_yr:
                Y *= (1 - shock_p / 100.0)

            investment_total = I_K[t] + I_D[t] + I_AI[t] + I_H[t]
            C = Y - investment_total
            C = max(C, 0.1 * Y)  # Min consumption

            Y_arr.append(Y)
            C_arr.append(C)
            welfare += rho**t * np.log(max(C, 1.0))

            # State transitions
            K = (1 - delta_K) * K + I_K[t]
            Dv = (1 - delta_D) * Dv + I_D[t]
            AIv = (1 - delta_AI) * AIv + I_AI[t]
            Hv = Hv + 0.8 * I_H[t] - 0.02 * Hv
            A = A * (1 + 0.003 * Dv + 0.002 * AIv + 0.004 * Hv)

        return welfare, np.array(Y_arr), np.array(C_arr)

    def objective(I_flat):
        w, _, _ = simulate(I_flat, shock_year if shock_enabled else None, shock_pct)
        return -w  # Minimize negative welfare

    # ── Solve NLP ────────────────────────────────────────────────
    cache_key = f"m8_{rho}_{shock_year}_{shock_pct}_{shock_enabled}"
    if cache_key not in st.session_state:
        with st.spinner("🧁 Đang tối ưu hóa (SLSQP)..."):
            from scipy.optimize import minimize

            x0 = np.ones(4 * T) * 500  # Initial guess
            bounds = [(100, 10000) for _ in range(4 * T)]

            # Constraint: C >= 0.1*Y (implemented inside simulate)
            res = minimize(
                objective, x0, method="SLSQP",
                bounds=bounds,
                options={"maxiter": 200, "ftol": 1e-4},
            )
            st.session_state[cache_key] = res.x

    I_opt = st.session_state[cache_key]
    welfare_opt, Y_opt, C_opt = simulate(
        I_opt, shock_year if shock_enabled else None, shock_pct
    )
    I_mat = I_opt.reshape(4, T)
    years = list(range(2026, 2036))

    # Baseline: equal investment
    I_baseline = np.ones(4 * T) * 500
    _, Y_base, C_base = simulate(I_baseline, shock_year if shock_enabled else None, shock_pct)

    # ── Metrics ──────────────────────────────────────────────────
    cols = st.columns(4)
    with cols[0]:
        st.metric("Welfare (W*)", f"{welfare_opt:.2f}")
    with cols[1]:
        st.metric("GDP 2035", f"{Y_opt[-1]:,.0f}")
    with cols[2]:
        growth = (Y_opt[-1] / Y_opt[0] - 1) * 100
        st.metric("Tăng trưởng tổng", f"{growth:.1f}%")
    with cols[3]:
        st.metric("C trung bình", f"{C_opt.mean():,.0f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Quỹ Đạo Y & C", "📊 Phân Bổ Đầu Tư", "⚖️ So Sánh Baseline"
    ])

    with tab1:
        st.markdown("### Quỹ đạo GDP (Y) và Tiêu dùng (C)")
        fig = line_chart(
            years,
            {"GDP (Y)": Y_opt.tolist(), "Tiêu dùng (C)": C_opt.tolist()},
            title="GDP & Tiêu dùng tối ưu (nghìn tỷ VND)", palette="peach_butter",
        )
        # Add shock marker
        if shock_enabled and shock_year:
            shock_idx = shock_year - 2026
            if 0 <= shock_idx < T:
                fig.add_vline(x=shock_year, line_dash="dash",
                              line_color=BAKERY_COLORS["rose_dark"], opacity=0.5)
                fig.add_annotation(x=shock_year, y=Y_opt[shock_idx],
                                   text=f"⚡ Cú sốc -{shock_pct}%",
                                   showarrow=True, arrowhead=2,
                                   font=dict(size=10, color=BAKERY_COLORS["rose_dark"]))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Phân bổ đầu tư theo năm")
        inv_labels = ["I_K (Vốn)", "I_D (Số hóa)", "I_AI", "I_H (Nhân lực)"]

        # Area chart
        inv_dict = {inv_labels[j]: I_mat[j].tolist() for j in range(4)}
        fig = area_chart(years, inv_dict, title="Phân bổ đầu tư tối ưu — Stacked Area", palette="caramel_milk")
        st.plotly_chart(fig, use_container_width=True)

        # Animated bar (using plotly express)
        anim_data = []
        for t in range(T):
            for j in range(4):
                anim_data.append({
                    "Năm": years[t], "Hạng mục": inv_labels[j], "Giá trị": I_mat[j, t]
                })
        anim_df = pd.DataFrame(anim_data)
        fig2 = px.bar(
            anim_df, x="Hạng mục", y="Giá trị", color="Hạng mục",
            animation_frame="Năm",
            color_discrete_sequence=PALETTES["rose_cream"],
            title="Phân bổ đầu tư theo năm (animated)",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Be Vietnam Pro", color=BAKERY_COLORS["text_secondary"]),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.markdown("### So sánh với Baseline (đầu tư đều)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=years, y=Y_opt.tolist(), name="Tối ưu", mode="lines+markers",
            line=dict(color=PALETTES["rose_cream"][0], width=3),
            marker=dict(size=7),
        ))
        fig.add_trace(go.Scatter(
            x=years, y=Y_base.tolist(), name="Baseline", mode="lines+markers",
            line=dict(color=PALETTES["olive_beige"][0], width=3, dash="dash"),
            marker=dict(size=7),
        ))
        fig.update_layout(**create_layout("GDP: Tối ưu vs Baseline", 450))
        st.plotly_chart(fig, use_container_width=True)

        improvement = (Y_opt[-1] - Y_base[-1]) / Y_base[-1] * 100
        st.markdown(
            f"<div class='ai-box'>"
            f"💡 GDP 2035 tối ưu cao hơn baseline <b>{improvement:.1f}%</b><br>"
            f"• Tối ưu: {Y_opt[-1]:,.0f} | Baseline: {Y_base[-1]:,.0f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # AI Panel
    render_ai_panel(
        "mod08",
        f"Welfare = {welfare_opt:.2f}, GDP 2035 = {Y_opt[-1]:,.0f}\n"
        f"Shock: {'Có' if shock_enabled else 'Không'} "
        f"({shock_year}, -{shock_pct}%)\n"
        f"Improvement vs baseline: {improvement:.1f}%",
    )
