"""Module 10 — Stochastic LP — Two-Stage Programming."""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go

from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    bar_chart,
)
from core.ai_agent import render_ai_panel


# ── Scenario Data ────────────────────────────────────────────────
SCENARIOS = [
    {"name": "Lạc quan", "prob": 0.30, "beta": [1.25, 1.35, 1.55, 1.05]},
    {"name": "Cơ sở", "prob": 0.45, "beta": [1.00, 1.10, 1.25, 0.95]},
    {"name": "Bi quan", "prob": 0.20, "beta": [0.75, 0.85, 0.90, 1.00]},
    {"name": "Khủng hoảng", "prob": 0.05, "beta": [0.40, 0.50, 0.55, 1.10]},
]
ITEMS = ["Hạ tầng (I)", "Số hóa (D)", "AI", "Nhân lực (H)"]
BETA_BASE = [1.00, 1.10, 1.25, 0.95]


def solve_stochastic(budget1, budget2, probs):
    """Solve the two-stage stochastic program."""
    n_s = len(SCENARIOS)
    prob = pulp.LpProblem("Stochastic_LP", pulp.LpMaximize)

    # Stage 1 variables
    x = [pulp.LpVariable(f"x_{j}", lowBound=0) for j in range(4)]
    # Stage 2 variables per scenario
    y = [[pulp.LpVariable(f"y_{s}_{j}", lowBound=0) for j in range(4)] for s in range(n_s)]

    # Objective: E[benefit]
    obj_terms = []
    for j in range(4):
        obj_terms.append(BETA_BASE[j] * x[j])
    for s in range(n_s):
        for j in range(4):
            obj_terms.append(probs[s] * SCENARIOS[s]["beta"][j] * y[s][j])
    prob += pulp.lpSum(obj_terms), "Expected_Benefit"

    # Stage 1 budget
    prob += pulp.lpSum(x) <= budget1, "Budget_S1"

    # Stage 2 budget per scenario
    for s in range(n_s):
        prob += pulp.lpSum(y[s]) <= budget2, f"Budget_S2_{s}"
        # AI recourse <= 0.5 * x_H
        prob += y[s][2] <= 0.5 * x[3], f"AI_Cap_{s}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status == 1:
        x_vals = [pulp.value(xi) for xi in x]
        y_vals = [[pulp.value(y[s][j]) for j in range(4)] for s in range(n_s)]
        obj_val = pulp.value(prob.objective)
        return x_vals, y_vals, obj_val
    return None, None, None


def solve_ev(budget1, budget2):
    """Solve deterministic EV (expected value) problem."""
    prob = pulp.LpProblem("EV", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{j}", lowBound=0) for j in range(4)]
    y = [pulp.LpVariable(f"y_{j}", lowBound=0) for j in range(4)]

    # Expected beta
    beta_exp = [sum(SCENARIOS[s]["prob"] * SCENARIOS[s]["beta"][j] for s in range(4)) for j in range(4)]

    prob += pulp.lpSum(BETA_BASE[j] * x[j] + beta_exp[j] * y[j] for j in range(4))
    prob += pulp.lpSum(x) <= budget1
    prob += pulp.lpSum(y) <= budget2
    prob += y[2] <= 0.5 * x[3]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if prob.status == 1:
        return [pulp.value(xi) for xi in x], [pulp.value(yi) for yi in y], pulp.value(prob.objective)
    return None, None, None


def solve_ws(budget1, budget2, probs):
    """Solve wait-and-see: perfect info for each scenario."""
    ws_vals = []
    for s in range(len(SCENARIOS)):
        prob = pulp.LpProblem(f"WS_{s}", pulp.LpMaximize)
        x = [pulp.LpVariable(f"x_{j}", lowBound=0) for j in range(4)]
        y = [pulp.LpVariable(f"y_{j}", lowBound=0) for j in range(4)]

        betas = SCENARIOS[s]["beta"]
        prob += pulp.lpSum(BETA_BASE[j] * x[j] + betas[j] * y[j] for j in range(4))
        prob += pulp.lpSum(x) <= budget1
        prob += pulp.lpSum(y) <= budget2
        prob += y[2] <= 0.5 * x[3]

        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        if prob.status == 1:
            ws_vals.append(pulp.value(prob.objective))
        else:
            ws_vals.append(0)

    ws = sum(probs[s] * ws_vals[s] for s in range(len(SCENARIOS)))
    return ws, ws_vals


def run():
    st.markdown("# 🧁 Module 10 — Stochastic LP (Two-Stage)")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Quy hoạch ngẫu nhiên hai giai đoạn — 4 kịch bản kinh tế: "
        "Lạc quan, Cơ sở, Bi quan, Khủng hoảng</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Stochastic LP")
    budget1 = st.sidebar.number_input("Budget Stage 1", 30000, 100000, 65000, 5000, key="m10_b1")
    budget2 = st.sidebar.number_input("Budget Stage 2", 5000, 30000, 15000, 2500, key="m10_b2")

    st.sidebar.markdown("#### Xác suất kịch bản")
    p1 = st.sidebar.slider("P(Lạc quan)", 0.0, 1.0, 0.30, 0.05, key="m10_p1")
    p2 = st.sidebar.slider("P(Cơ sở)", 0.0, 1.0, 0.45, 0.05, key="m10_p2")
    p3 = st.sidebar.slider("P(Bi quan)", 0.0, 1.0, 0.20, 0.05, key="m10_p3")
    p4 = 1.0 - p1 - p2 - p3
    p4 = max(0, p4)
    st.sidebar.info(f"P(Khủng hoảng) = {p4:.2f}")
    probs = [p1, p2, p3, p4]

    # ── Solve ────────────────────────────────────────────────────
    x_sp, y_sp, sp_val = solve_stochastic(budget1, budget2, probs)
    x_ev, y_ev, ev_val = solve_ev(budget1, budget2)
    ws_val, ws_details = solve_ws(budget1, budget2, probs)

    # EEV: use EV decisions in stochastic context
    eev_val = 0
    if x_ev and y_ev:
        for s in range(len(SCENARIOS)):
            benefit_s = sum(BETA_BASE[j] * x_ev[j] + SCENARIOS[s]["beta"][j] * y_ev[j] for j in range(4))
            eev_val += probs[s] * benefit_s

    if not sp_val:
        st.error("❌ Bài toán không có nghiệm khả thi.")
        return

    evpi = ws_val - sp_val
    vss = sp_val - eev_val

    # Metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("SP (Stochastic)", f"{sp_val:,.0f}")
    with cols[1]:
        st.metric("WS (Wait & See)", f"{ws_val:,.0f}")
    with cols[2]:
        st.metric("EVPI", f"{evpi:,.0f}")
    with cols[3]:
        st.metric("VSS", f"{vss:,.0f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊 SP vs EV (Stage 1)", "📦 Stage 2 & Box Plot", "📋 EVPI & VSS"
    ])

    with tab1:
        st.markdown("### So sánh quyết định Stage 1: SP vs EV")
        if x_sp and x_ev:
            fig = bar_chart(
                ITEMS,
                {"SP (Stochastic)": x_sp, "EV (Expected Value)": x_ev},
                title="Phân bổ Stage 1 — SP vs EV", palette="peach_butter",
                barmode="group",
            )
            st.plotly_chart(fig, use_container_width=True)

            comp_df = pd.DataFrame({
                "Hạng mục": ITEMS,
                "SP": [round(v, 1) for v in x_sp],
                "EV": [round(v, 1) for v in x_ev],
                "Chênh lệch": [round(x_sp[j] - x_ev[j], 1) for j in range(4)],
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Phân bổ Stage 2 theo kịch bản")
        if y_sp:
            # Stacked bar for stage 2
            s2_data = {}
            for j, item in enumerate(ITEMS):
                s2_data[item] = [y_sp[s][j] for s in range(len(SCENARIOS))]
            scen_names = [sc["name"] for sc in SCENARIOS]

            fig = bar_chart(
                scen_names, s2_data,
                title="Stage 2 — Phân bổ theo kịch bản", palette="caramel_milk",
                barmode="stack", text_auto=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Box plot: total recourse across scenarios
            st.markdown("### Box Plot — Tổng đầu tư Stage 2 theo kịch bản")
            totals_s2 = [sum(y_sp[s]) for s in range(len(SCENARIOS))]
            fig_box = go.Figure()
            fig_box.add_trace(go.Box(
                y=totals_s2, name="Stage 2 Total",
                marker_color=BAKERY_COLORS["rose"],
                boxpoints="all",
                text=scen_names,
            ))
            fig_box.update_layout(**create_layout("Phân tán Stage 2", 350))
            st.plotly_chart(fig_box, use_container_width=True)

    with tab3:
        st.markdown("### Bảng EVPI & VSS")

        evpi_df = pd.DataFrame({
            "Chỉ số": ["WS (Wait & See)", "SP (Stochastic)", "EEV", "EVPI = WS - SP", "VSS = SP - EEV"],
            "Giá trị": [round(ws_val, 1), round(sp_val, 1), round(eev_val, 1),
                         round(evpi, 1), round(vss, 1)],
        })
        st.dataframe(evpi_df, use_container_width=True, hide_index=True)

        st.markdown(
            f"<div class='ai-box'>"
            f"💡 <b>EVPI = {evpi:,.0f}</b>: Giá trị tối đa của thông tin hoàn hảo. "
            f"Nếu biết trước kịch bản, ta sẽ cải thiện được {evpi:,.0f} đơn vị.<br><br>"
            f"💡 <b>VSS = {vss:,.0f}</b>: Giá trị của mô hình ngẫu nhiên. "
            f"Dùng SP thay vì EV giúp cải thiện {vss:,.0f} đơn vị."
            f"</div>",
            unsafe_allow_html=True,
        )

        # WS per scenario
        st.markdown("#### Chi tiết WS theo kịch bản")
        ws_df = pd.DataFrame({
            "Kịch bản": [s["name"] for s in SCENARIOS],
            "Xác suất": probs,
            "WS*": [round(v, 1) for v in ws_details],
            "Đóng góp": [round(probs[i] * ws_details[i], 1) for i in range(len(SCENARIOS))],
        })
        st.dataframe(ws_df, use_container_width=True, hide_index=True)

    # AI Panel
    render_ai_panel(
        "mod10",
        f"SP = {sp_val:,.0f}, WS = {ws_val:,.0f}\n"
        f"EVPI = {evpi:,.0f}, VSS = {vss:,.0f}\n"
        f"Budget S1={budget1:,}, S2={budget2:,}",
    )
