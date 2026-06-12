"""Module 7 — NSGA-II Pareto — Tối ưu đa mục tiêu 4 objectives."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from core.visualization import (
    BAKERY_COLORS, PALETTES, COLORSCALES, create_layout,
    treemap_chart,
)
from core.ai_agent import render_ai_panel


# ── Parameters ───────────────────────────────────────────────────
REGIONS = ["TD&MN phía Bắc", "ĐB Sông Hồng", "Bắc Trung Bộ+DHMT", "Tây Nguyên", "Đông Nam Bộ", "ĐB Sông Cửu Long"]
ITEMS = ["Hạ tầng (I)", "Số hóa (D)", "AI", "Nhân lực (H)"]

BETA = np.array([
    [1.15, 0.85, 0.55, 1.30],
    [0.95, 1.25, 1.40, 1.05],
    [1.05, 0.95, 0.85, 1.15],
    [1.20, 0.75, 0.45, 1.35],
    [0.90, 1.30, 1.55, 1.00],
    [1.10, 0.85, 0.65, 1.25],
])
E_COEF = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])
RHO = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])
SIGMA = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])


def run():
    st.markdown("# 🧁 Module 7 — NSGA-II Pareto Multi-Objective")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Tối ưu đa mục tiêu: GDP Growth, Công bằng vùng, CO₂, Rủi ro — "
        "24 biến, 4 mục tiêu, 14 ràng buộc bất phương trình</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số NSGA-II")
    total_budget = st.sidebar.number_input("Ngân sách tổng", 30000, 80000, 50000, 5000, key="m7_budget")
    pop_size = st.sidebar.slider("Population size", 20, 100, 50, 10, key="m7_pop")
    n_gen = st.sidebar.slider("Số thế hệ", 20, 150, 50, 10, key="m7_gen")

    st.sidebar.markdown("#### Trọng số TOPSIS chọn nghiệm")
    w_gdp = st.sidebar.slider("w GDP", 0.0, 1.0, 0.40, 0.05, key="m7_wgdp")
    w_gini = st.sidebar.slider("w Công bằng", 0.0, 1.0, 0.25, 0.05, key="m7_wgini")
    w_co2 = st.sidebar.slider("w CO₂", 0.0, 1.0, 0.20, 0.05, key="m7_wco2")
    w_risk = st.sidebar.slider("w Rủi ro", 0.0, 1.0, 0.15, 0.05, key="m7_wrisk")

    # ── Run NSGA-II ──────────────────────────────────────────────
    cache_key = f"m7_result_{total_budget}_{pop_size}_{n_gen}"
    if cache_key not in st.session_state:
        with st.spinner("🧁 Đang chạy NSGA-II..."):
            try:
                from pymoo.core.problem import ElementwiseProblem
                from pymoo.algorithms.moo.nsga2 import NSGA2
                from pymoo.operators.crossover.sbx import SBX
                from pymoo.operators.mutation.pm import PM
                from pymoo.optimize import minimize as pymoo_minimize
                from pymoo.termination import get_termination

                class VNProblem(ElementwiseProblem):
                    def __init__(self):
                        super().__init__(
                            n_var=24, n_obj=4, n_ieq_constr=14,
                            xl=np.zeros(24), xu=np.ones(24) * 12000,
                        )

                    def _evaluate(self, x, out, *args, **kwargs):
                        X = x.reshape(6, 4)
                        sums = X.sum(axis=1)

                        # f1: GDP gain (maximize → negate for minimization)
                        f1 = -np.sum(BETA * X)
                        # f2: Gini (MAD) — minimize
                        f2 = np.mean(np.abs(sums - sums.mean()))
                        # f3: CO2 — minimize
                        f3 = np.sum(E_COEF * (X[:, 0] + X[:, 2]))
                        # f4: Net Risk — minimize
                        f4 = np.sum(RHO * X[:, 2]) - np.sum(SIGMA * X[:, 3])

                        out["F"] = [f1, f2, f3, f4]

                        # Constraints (≤ 0 feasible)
                        G = []
                        G.append(x.sum() - total_budget)         # Budget
                        G.append(12000 - X[:, 3].sum())          # Min H
                        for r in range(6):
                            G.append(5000 - sums[r])             # Min per region
                        for r in range(6):
                            G.append(sums[r] - 12000)            # Max per region
                        out["G"] = G

                algo = NSGA2(
                    pop_size=pop_size,
                    crossover=SBX(eta=15, prob=0.9),
                    mutation=PM(eta=20),
                    eliminate_duplicates=True,
                )
                problem = VNProblem()
                res = pymoo_minimize(
                    problem, algo,
                    get_termination("n_gen", n_gen),
                    seed=42, verbose=False,
                )
                st.session_state[cache_key] = (res.F, res.X)
            except ImportError:
                st.error("⚠️ pymoo chưa được cài đặt. Chạy: pip install pymoo>=0.6.1")
                return
            except Exception as e:
                st.error(f"⚠️ Lỗi NSGA-II: {e}")
                return

    F, X_solutions = st.session_state[cache_key]
    n_sol = len(F)

    # ── TOPSIS on Pareto front ───────────────────────────────────
    w_topsis = np.array([w_gdp, w_gini, w_co2, w_risk])
    w_topsis = w_topsis / w_topsis.sum()

    # Normalize F
    F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-12)
    # All objectives are minimized, so ideal = 0, anti-ideal = 1
    S_plus = np.sqrt(((F_norm * w_topsis) ** 2).sum(axis=1))
    S_minus = np.sqrt((((1 - F_norm) * w_topsis) ** 2).sum(axis=1))
    C_star = S_minus / (S_plus + S_minus + 1e-12)
    best_idx = np.argmax(C_star)
    best_X = X_solutions[best_idx].reshape(6, 4)

    # Metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Nghiệm Pareto", f"{n_sol}")
    with cols[1]:
        st.metric("GDP Gain", f"{-F[best_idx, 0]:,.0f}")
    with cols[2]:
        st.metric("Gini (MAD)", f"{F[best_idx, 1]:,.0f}")
    with cols[3]:
        st.metric("C* (TOPSIS)", f"{C_star[best_idx]:.4f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "🌐 Pareto 3D", "📊 MRS & Parallel", "🏆 Nghiệm Thỏa Hiệp"
    ])

    with tab1:
        st.markdown("### Pareto Front 3D — f1 × f2 × f3, color = f4")
        fig = go.Figure(go.Scatter3d(
            x=-F[:, 0], y=F[:, 1], z=F[:, 2],
            mode="markers",
            marker=dict(
                size=4, color=F[:, 3],
                colorscale=COLORSCALES["caramel"],
                colorbar=dict(title="f4 (Rủi ro)"),
                opacity=0.75,
            ),
            hovertemplate="GDP Gain: %{x:,.0f}<br>Gini: %{y:,.0f}<br>CO₂: %{z:,.0f}<extra></extra>",
        ))
        # Highlight best
        fig.add_trace(go.Scatter3d(
            x=[-F[best_idx, 0]], y=[F[best_idx, 1]], z=[F[best_idx, 2]],
            mode="markers",
            marker=dict(size=10, color=BAKERY_COLORS["rose"], symbol="diamond",
                        line=dict(width=2, color="white")),
            name="Nghiệm thỏa hiệp",
        ))
        fig.update_layout(
            **create_layout("Pareto Front (GDP Gain × Gini × CO₂)", 550),
            scene=dict(
                xaxis=dict(title="GDP Gain", gridcolor="rgba(181,139,103,0.15)"),
                yaxis=dict(title="Gini (MAD)", gridcolor="rgba(181,139,103,0.15)"),
                zaxis=dict(title="CO₂", gridcolor="rgba(181,139,103,0.15)"),
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Marginal Rate of Substitution (MRS)")
        # Sort by f2 (Gini)
        sort_idx = np.argsort(F[:, 1])
        F_sorted = F[sort_idx]

        mrs_data = []
        step = max(1, n_sol // 10)
        for i in range(step, len(F_sorted), step):
            df1 = -F_sorted[i, 0] - (-F_sorted[i - step, 0])
            df2 = F_sorted[i, 1] - F_sorted[i - step, 1]
            if abs(df2) > 1e-6:
                mrs = abs(df1 / df2)
                mrs_data.append({
                    "GDP Gain Δ": round(df1, 1),
                    "Gini Δ": round(df2, 1),
                    "MRS (|Δf1/Δf2|)": round(mrs, 4),
                })

        if mrs_data:
            st.dataframe(pd.DataFrame(mrs_data), use_container_width=True, hide_index=True)

        # Parallel Coordinates
        st.markdown("### Parallel Coordinates — Top 20 nghiệm")
        top_indices = np.argsort(C_star)[-20:]
        pc_df = pd.DataFrame(
            F[top_indices],
            columns=["GDP Gain (neg)", "Gini", "CO₂", "Rủi ro"],
        )
        pc_df["C*"] = C_star[top_indices]
        pc_df["GDP Gain (neg)"] = -pc_df["GDP Gain (neg)"]

        fig = go.Figure(go.Parcoords(
            line=dict(
                color=pc_df["C*"],
                colorscale=COLORSCALES["olive"],
                showscale=True,
                colorbar=dict(title="C*"),
            ),
            dimensions=[
                dict(label="GDP Gain", values=pc_df["GDP Gain (neg)"]),
                dict(label="Gini (MAD)", values=pc_df["Gini"]),
                dict(label="CO₂", values=pc_df["CO₂"]),
                dict(label="Rủi ro", values=pc_df["Rủi ro"]),
            ],
        ))
        fig.update_layout(**create_layout("Parallel Coordinates — Top 20", 500))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Nghiệm thỏa hiệp (TOPSIS trên Pareto)")

        # Allocation table
        alloc_df = pd.DataFrame(best_X, columns=ITEMS, index=REGIONS)
        alloc_df["Tổng"] = alloc_df.sum(axis=1)
        alloc_df.loc["Tổng"] = alloc_df.sum()
        st.dataframe(alloc_df.round(0), use_container_width=True)

        # Treemap of best solution
        labels, parents, values = ["Tổng"], [""], [0]
        for r, rname in enumerate(REGIONS):
            labels.append(rname)
            parents.append("Tổng")
            values.append(0)
            for j, jname in enumerate(ITEMS):
                labels.append(f"{rname}-{jname}")
                parents.append(rname)
                values.append(max(0, best_X[r, j]))

        fig = treemap_chart(labels, parents, values,
                            title="Phân bổ ngân sách — Nghiệm thỏa hiệp", palette="rose_cream")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f"<div class='ai-box'>"
            f"💎 <b>Nghiệm thỏa hiệp</b> (C* = {C_star[best_idx]:.4f}):<br>"
            f"• GDP Gain: {-F[best_idx,0]:,.0f} | Gini: {F[best_idx,1]:,.0f} | "
            f"CO₂: {F[best_idx,2]:,.0f} | Rủi ro: {F[best_idx,3]:,.0f}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # AI Panel
    render_ai_panel(
        "mod07",
        f"Pareto solutions: {n_sol}, Best C*={C_star[best_idx]:.4f}\n"
        f"GDP Gain={-F[best_idx,0]:,.0f}, Gini={F[best_idx,1]:,.0f}, "
        f"CO2={F[best_idx,2]:,.0f}, Risk={F[best_idx,3]:,.0f}",
    )
