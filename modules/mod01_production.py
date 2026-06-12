"""Module 1 — Hàm sản xuất Cobb-Douglas mở rộng cho kinh tế số Việt Nam."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.data_loader import load_macro, YEARS, K, L, D, AI_FIRMS, H
from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    line_chart, bar_chart, waterfall_chart,
)
from core.ai_agent import render_ai_panel


def run():
    st.markdown("# 🧁 Module 1 — Hàm Sản Xuất Cobb-Douglas Mở Rộng")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Phân tích đóng góp các yếu tố sản xuất vào tăng trưởng GDP Việt Nam 2020-2025, "
        "với các yếu tố mở rộng: Kinh tế số (D), AI (δ), Nhân lực số (H)</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar Controls ─────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Cobb-Douglas")
    alpha = st.sidebar.slider("α (Vốn K)", 0.01, 0.60, 0.33, 0.01, key="m1_alpha")
    beta = st.sidebar.slider("β (Lao động L)", 0.01, 0.60, 0.42, 0.01, key="m1_beta")
    gamma = st.sidebar.slider("γ (Kinh tế số D)", 0.01, 0.60, 0.10, 0.01, key="m1_gamma")
    delta = st.sidebar.slider("δ (AI)", 0.01, 0.60, 0.08, 0.01, key="m1_delta")
    theta = st.sidebar.slider("θ (Nhân lực H)", 0.01, 0.60, 0.07, 0.01, key="m1_theta")

    rts = alpha + beta + gamma + delta + theta
    if abs(rts - 1.0) < 0.01:
        rts_label, rts_color = "CRS", "badge-olive"
    elif rts > 1.0:
        rts_label, rts_color = "IRS", "badge-caramel"
    else:
        rts_label, rts_color = "DRS", "badge-rose"

    st.sidebar.markdown(
        f"**Tổng hệ số**: {rts:.2f} "
        f"<span class='badge {rts_color}'>{rts_label}</span>",
        unsafe_allow_html=True,
    )

    # ── Load Data ────────────────────────────────────────────────
    macro = load_macro()
    Y = macro["GDP_trillion_VND"].values
    K_arr = np.array(K, dtype=float)
    L_arr = np.array(L, dtype=float)
    D_arr = np.array(D, dtype=float)
    AI_arr = np.array(AI_FIRMS, dtype=float)
    H_arr = np.array(H, dtype=float)

    # ── Calculate TFP ────────────────────────────────────────────
    composite = (K_arr**alpha) * (L_arr**beta) * (D_arr**gamma) * (AI_arr**delta) * (H_arr**theta)
    A = Y / composite  # TFP

    # ── Growth Accounting ────────────────────────────────────────
    dln_Y = np.diff(np.log(Y))
    dln_K = np.diff(np.log(K_arr))
    dln_L = np.diff(np.log(L_arr))
    dln_D = np.diff(np.log(D_arr))
    dln_AI = np.diff(np.log(AI_arr))
    dln_H = np.diff(np.log(H_arr))
    dln_A = np.diff(np.log(A))

    contributions = {
        "TFP (A)": dln_A * 100,
        "Vốn (K)": alpha * dln_K * 100,
        "Lao động (L)": beta * dln_L * 100,
        "Kinh tế số (D)": gamma * dln_D * 100,
        "AI": delta * dln_AI * 100,
        "Nhân lực (H)": theta * dln_H * 100,
    }

    # ── Metrics Row ──────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("GDP 2025", f"{Y[-1]:,.0f} nghìn tỷ", f"+{(Y[-1]/Y[-2]-1)*100:.1f}%")
    with col2:
        st.metric("TFP 2025", f"{A[-1]:.2f}", f"+{(A[-1]/A[-2]-1)*100:.1f}%")
    with col3:
        st.metric("KTS/GDP", f"{D_arr[-1]:.1f}%", f"+{D_arr[-1]-D_arr[-2]:.1f}pp")
    with col4:
        st.metric("DN số", f"{AI_arr[-1]:.1f}K", f"+{AI_arr[-1]-AI_arr[-2]:.1f}K")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 TFP Trend", "📊 Phân Rã Tăng Trưởng", "🔮 Dự Báo 2030", "🌐 Bề Mặt 3D"
    ])

    with tab1:
        st.markdown("### Xu hướng Năng suất Nhân tố Tổng hợp (TFP)")
        fig = line_chart(YEARS, A.tolist(), title="TFP (A) — 2020-2025", palette="rose_cream")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Bảng TFP chi tiết:**")
        tfp_df = pd.DataFrame({
            "Năm": YEARS,
            "GDP (nghìn tỷ VND)": Y,
            "TFP (A)": np.round(A, 4),
            "Tăng TFP (%)": [np.nan] + list(np.round((np.diff(A) / A[:-1]) * 100, 2)),
        })
        st.dataframe(tfp_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Phân rã đóng góp tăng trưởng GDP")
        years_diff = [f"{YEARS[i]}-{YEARS[i+1]}" for i in range(len(YEARS)-1)]

        # Stacked bar
        fig = bar_chart(
            years_diff, contributions,
            title="Đóng góp vào tăng trưởng GDP (điểm %)",
            palette="caramel_milk", barmode="stack", text_auto=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Waterfall for latest year
        st.markdown(f"#### Waterfall {YEARS[-2]}-{YEARS[-1]}")
        wf_cats = list(contributions.keys()) + ["Tổng tăng trưởng"]
        wf_vals = [contributions[k][-1] for k in contributions.keys()] + [dln_Y[-1] * 100]
        fig_wf = waterfall_chart(wf_cats, wf_vals, title=f"Phân rã tăng trưởng {YEARS[-2]}-{YEARS[-1]}")
        st.plotly_chart(fig_wf, use_container_width=True)

    with tab3:
        st.markdown("### Dự báo GDP đến 2030")
        st.markdown(
            "<p style='color:#9B8B7A; font-size:0.85rem;'>"
            "Giả định: D→30%, AI→100K DN, H→35%, K&L +6%/năm, TFP +1.2%/năm</p>",
            unsafe_allow_html=True,
        )

        # Forecast
        T_forecast = 5
        K_f, L_f, D_f, AI_f, H_f, A_f = K_arr[-1], L_arr[-1], D_arr[-1], AI_arr[-1], H_arr[-1], A[-1]
        D_target, AI_target, H_target = 30.0, 100.0, 35.0
        forecast_years = list(range(2026, 2031))
        forecast_Y = []

        for t in range(T_forecast):
            K_f *= 1.06
            L_f *= 1.06
            D_f += (D_target - D_arr[-1]) / T_forecast
            AI_f += (AI_target - AI_arr[-1]) / T_forecast
            H_f += (H_target - H_arr[-1]) / T_forecast
            A_f *= 1.012
            y_f = A_f * (K_f**alpha) * (L_f**beta) * (D_f**gamma) * (AI_f**delta) * (H_f**theta)
            forecast_Y.append(y_f)

        all_years = YEARS + forecast_years
        all_Y = list(Y) + forecast_Y

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=YEARS, y=list(Y), name="Thực tế", mode="lines+markers",
            line=dict(color=PALETTES["rose_cream"][0], width=3),
            marker=dict(size=8),
        ))
        fig.add_trace(go.Scatter(
            x=forecast_years, y=forecast_Y, name="Dự báo", mode="lines+markers",
            line=dict(color=PALETTES["olive_beige"][0], width=3, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
        ))
        fig.update_layout(**create_layout("GDP Thực tế & Dự báo 2030 (nghìn tỷ VND)", 450))
        st.plotly_chart(fig, use_container_width=True)

        st.metric("GDP dự báo 2030", f"{forecast_Y[-1]:,.0f} nghìn tỷ VND",
                  f"+{(forecast_Y[-1]/Y[-1]-1)*100:.0f}% so với 2025")

    with tab4:
        st.markdown("### Bề mặt sản xuất — D × AI")
        d_range = np.linspace(5, 40, 30)
        ai_range = np.linspace(30, 150, 30)
        D_grid, AI_grid = np.meshgrid(d_range, ai_range)

        K_fix, L_fix, H_fix, A_fix = K_arr[-1], L_arr[-1], H_arr[-1], A[-1]
        Y_surface = A_fix * (K_fix**alpha) * (L_fix**beta) * (D_grid**gamma) * (AI_grid**delta) * (H_fix**theta)

        fig = go.Figure(go.Surface(
            z=Y_surface, x=d_range, y=ai_range,
            colorscale=[[0, "#F7EFE7"], [0.3, "#F2D0D9"], [0.6, "#E8B7C4"], [1, "#B58B67"]],
            contours=dict(
                z=dict(show=True, usecolormap=True, highlightcolor="white", project_z=True)
            ),
            hovertemplate="D: %{x:.1f}%<br>AI: %{y:.0f}K<br>GDP: %{z:,.0f}<extra></extra>",
        ))
        fig.update_layout(
            **create_layout("Bề mặt GDP = f(D, AI) | K, L, H cố định tại 2025", 550),
            scene=dict(
                xaxis=dict(title="Kinh tế số D (%)", gridcolor="rgba(181,139,103,0.15)"),
                yaxis=dict(title="DN Công nghệ số AI (nghìn)", gridcolor="rgba(181,139,103,0.15)"),
                zaxis=dict(title="GDP (nghìn tỷ VND)", gridcolor="rgba(181,139,103,0.15)"),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── AI Panel ─────────────────────────────────────────────────
    render_ai_panel(
        "mod01",
        f"TFP 2025: {A[-1]:.4f}, Tăng trưởng TFP: {(A[-1]/A[-2]-1)*100:.1f}%\n"
        f"GDP dự báo 2030: {forecast_Y[-1]:,.0f} nghìn tỷ VND\n"
        f"Hệ số: α={alpha}, β={beta}, γ={gamma}, δ={delta}, θ={theta} (RTS={rts:.2f})\n"
        f"Đóng góp lớn nhất {YEARS[-2]}-{YEARS[-1]}: Vốn K",
    )
