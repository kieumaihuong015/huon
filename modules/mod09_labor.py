"""Module 9 — Mô Phỏng Lao Động — NetJob Analysis."""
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


# ── Sector Data ──────────────────────────────────────────────────
SECTORS = pd.DataFrame({
    "name": ["Nông-Lâm-TS", "CN CBCT", "Xây dựng", "BB-BL",
             "TC-NH", "Logistics", "CNTT", "Giáo dục"],
    "labor_mil": [13.2, 11.5, 4.8, 7.8, 0.55, 1.95, 0.62, 2.15],
    "risk": [0.18, 0.42, 0.25, 0.38, 0.52, 0.35, 0.28, 0.22],
    "a1": [8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5],
    "b1": [45, 28, 35, 32, 22, 30, 20, 55],
    "c1": [5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5],
    "d1": [50, 32, 42, 38, 26, 36, 24, 62],
})
N_SECTORS = len(SECTORS)


def run():
    st.markdown("# 🧁 Module 9 — Mô Phỏng Thị Trường Lao Động")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "NetJob = NewJob + Upgrade - Displaced — 8 ngành kinh tế, "
        "tối ưu phân bổ ngân sách AI & đào tạo</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Lao Động")
    budget_total = st.sidebar.number_input("Ngân sách tổng (tỷ VND)", 10000, 60000, 30000, 5000, key="m9_budget")
    min_pct = st.sidebar.slider("Min % mỗi ngành", 1, 10, 3, 1, key="m9_min")
    max_pct = st.sidebar.slider("Max % mỗi ngành", 15, 40, 25, 1, key="m9_max")

    # ── Solve LP ─────────────────────────────────────────────────
    prob = pulp.LpProblem("Labor_Opt", pulp.LpMaximize)
    x_AI = [pulp.LpVariable(f"xAI_{i}", lowBound=0) for i in range(N_SECTORS)]
    x_H = [pulp.LpVariable(f"xH_{i}", lowBound=0) for i in range(N_SECTORS)]

    # NetJob_i = a1*x_AI + b1*x_H - c1*risk*x_AI
    netjob_exprs = []
    for i in range(N_SECTORS):
        s = SECTORS.iloc[i]
        nj = s["a1"] * x_AI[i] + s["b1"] * x_H[i] - s["c1"] * s["risk"] * x_AI[i]
        netjob_exprs.append(nj)

    # Objective: max total NetJob
    prob += pulp.lpSum(netjob_exprs), "Total_NetJob"

    # Budget
    prob += pulp.lpSum(x_AI[i] + x_H[i] for i in range(N_SECTORS)) <= budget_total, "Budget"

    # Min/Max per sector
    for i in range(N_SECTORS):
        prob += x_AI[i] + x_H[i] >= min_pct / 100.0 * budget_total, f"Min_{i}"
        prob += x_AI[i] + x_H[i] <= max_pct / 100.0 * budget_total, f"Max_{i}"

    # NetJob >= 0 per sector
    for i in range(N_SECTORS):
        s = SECTORS.iloc[i]
        prob += s["a1"] * x_AI[i] + s["b1"] * x_H[i] - s["c1"] * s["risk"] * x_AI[i] >= 0, f"NetPos_{i}"

    # Displaced <= RetrainCap
    for i in range(N_SECTORS):
        s = SECTORS.iloc[i]
        prob += s["c1"] * s["risk"] * x_AI[i] <= s["d1"] * x_H[i], f"Retrain_{i}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if prob.status != 1:
        st.error("❌ Bài toán không có nghiệm khả thi.")
        return

    # Extract results
    results = []
    for i in range(N_SECTORS):
        s = SECTORS.iloc[i]
        ai_val = pulp.value(x_AI[i])
        h_val = pulp.value(x_H[i])
        new_job = s["a1"] * ai_val
        upgrade = s["b1"] * h_val
        displaced = s["c1"] * s["risk"] * ai_val
        net_job = new_job + upgrade - displaced
        retrain_cap = s["d1"] * h_val
        results.append({
            "Ngành": s["name"],
            "x_AI": round(ai_val, 1),
            "x_H": round(h_val, 1),
            "NewJob": round(new_job, 0),
            "Upgrade": round(upgrade, 0),
            "Displaced": round(displaced, 0),
            "NetJob": round(net_job, 0),
            "RetrainCap": round(retrain_cap, 0),
        })

    res_df = pd.DataFrame(results)
    total_netjob = res_df["NetJob"].sum()
    total_displaced = res_df["Displaced"].sum()

    # Metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Tổng NetJob", f"{total_netjob:,.0f}")
    with cols[1]:
        st.metric("Việc làm mới", f"{res_df['NewJob'].sum():,.0f}")
    with cols[2]:
        st.metric("Bị thay thế", f"{total_displaced:,.0f}")
    with cols[3]:
        st.metric("Nâng cấp", f"{res_df['Upgrade'].sum():,.0f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Stacked Bar NetJob", "🔄 Sankey Dịch Chuyển", "🏭 Phân Tích CBCT", "📉 Job Polarization"
    ])

    with tab1:
        st.markdown("### NetJob = NewJob + Upgrade - Displaced")
        fig = bar_chart(
            res_df["Ngành"].tolist(),
            {
                "NewJob": res_df["NewJob"].tolist(),
                "Upgrade": res_df["Upgrade"].tolist(),
                "Displaced (-)": (-res_df["Displaced"]).tolist(),
            },
            title="Phân rã NetJob theo ngành", palette="rose_cream",
            barmode="relative", text_auto=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(res_df, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### Sankey — Dòng dịch chuyển lao động (Top 3)")
        # Top 3 sectors by displaced
        top3 = res_df.nlargest(3, "Displaced")

        labels = []
        sources, targets, values, colors = [], [], [], []

        for _, row in top3.iterrows():
            name = row["Ngành"]
            idx_base = len(labels)
            labels += [f"{name}\n(Hiện tại)", f"Mất việc", f"Đào tạo lại", f"Việc mới"]

            # Current → Displaced
            sources.append(idx_base)
            targets.append(idx_base + 1)
            values.append(max(1, row["Displaced"]))
            colors.append("rgba(232,183,196,0.4)")

            # Displaced → Retrain
            sources.append(idx_base + 1)
            targets.append(idx_base + 2)
            values.append(max(1, min(row["Displaced"], row["RetrainCap"])))
            colors.append("rgba(168,160,106,0.4)")

            # Retrain → New Jobs
            sources.append(idx_base + 2)
            targets.append(idx_base + 3)
            values.append(max(1, row["NewJob"]))
            colors.append("rgba(181,139,103,0.4)")

        fig = go.Figure(go.Sankey(
            node=dict(
                label=labels,
                color=[BAKERY_COLORS["rose_light"]] * len(labels),
                pad=20,
            ),
            link=dict(source=sources, target=targets, value=values, color=colors),
        ))
        fig.update_layout(**create_layout("Sankey — Dịch chuyển lao động Top 3 ngành", 500))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### Phân tích chi tiết — CN Chế biến Chế tạo")
        cbct_idx = SECTORS[SECTORS["name"] == "CN CBCT"].index[0]
        cbct = res_df.iloc[cbct_idx]

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Lao động hiện tại", f"{SECTORS.iloc[cbct_idx]['labor_mil']:.1f} triệu")
            st.metric("Rủi ro TĐH", f"{SECTORS.iloc[cbct_idx]['risk']*100:.0f}%")
        with c2:
            st.metric("NetJob", f"{cbct['NetJob']:,.0f}")
            st.metric("Displaced", f"{cbct['Displaced']:,.0f}")

        # Breakdown pie
        from core.visualization import pie_chart
        fig = pie_chart(
            ["NewJob", "Upgrade", "Displaced"],
            [abs(cbct["NewJob"]), abs(cbct["Upgrade"]), abs(cbct["Displaced"])],
            title="CBCT — Cấu trúc việc làm", palette="caramel_milk",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Job Polarization Curve")
        st.markdown(
            "<p style='color:#9B8B7A; font-size:0.85rem;'>"
            "Minh họa sự chuyển đổi từ phân phối chuông → chữ U "
            "(tăng việc cao/thấp kỹ năng, giảm việc trung bình)</p>",
            unsafe_allow_html=True,
        )

        x_skill = np.linspace(0, 10, 100)
        # Before: bell curve
        y_before = np.exp(-0.5 * ((x_skill - 5) / 1.5) ** 2)
        # After: U-shape (bimodal)
        y_after = 0.6 * np.exp(-0.5 * ((x_skill - 2) / 1.2) ** 2) + \
                  0.8 * np.exp(-0.5 * ((x_skill - 8) / 1.2) ** 2) + 0.15

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_skill, y=y_before, name="Trước CĐS", mode="lines",
            line=dict(color=PALETTES["olive_beige"][0], width=3),
            fill="tozeroy", fillcolor="rgba(168,160,106,0.15)",
        ))
        fig.add_trace(go.Scatter(
            x=x_skill, y=y_after, name="Sau CĐS", mode="lines",
            line=dict(color=PALETTES["rose_cream"][0], width=3),
            fill="tozeroy", fillcolor="rgba(232,183,196,0.15)",
        ))
        layout = create_layout("Job Polarization — Bell → U-shape", 400)
        layout["xaxis"]["title"] = "Mức kỹ năng (thấp → cao)"
        layout["yaxis"]["title"] = "Mật độ việc làm"
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    # AI Panel
    render_ai_panel(
        "mod09",
        f"Total NetJob = {total_netjob:,.0f}\n"
        f"Displaced = {total_displaced:,.0f}\n"
        f"Budget = {budget_total:,}\n"
        f"Top displaced sector: {res_df.iloc[res_df['Displaced'].argmax()]['Ngành']}",
    )
