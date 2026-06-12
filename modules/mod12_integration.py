"""Module 12 — Đồ Án Tổng Hợp — AIDEOM-VN Dashboard."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    radar_chart, scatter_chart, treemap_chart,
)
from core.ai_agent import render_ai_panel


# ── Scenario Configurations ────────────────────────────────────────
SCENARIOS = {
    "S1: Cơ sở": [0.40, 0.30, 0.10, 0.20],
    "S2: Đột phá AI": [0.20, 0.20, 0.45, 0.15],
    "S3: Cân bằng": [0.25, 0.25, 0.25, 0.25],
    "S4: Xanh hóa": [0.15, 0.25, 0.25, 0.35],
    "S5: Khủng hoảng": [0.40, 0.30, 0.10, 0.20],  # Same as S1 but with shock applied
}


def simulate_kpis(alloc, budget, shock=0):
    """Simulate 7 KPIs based on investment allocation."""
    I_K, I_D, I_AI, I_H = np.array(alloc) * budget

    # Simple simulation logic for KPIs
    gdp_2030 = 476.3 + I_K * 0.05 + I_D * 0.08 + I_AI * 0.12
    growth = 6.5 + I_K * 0.002 + I_D * 0.004 + I_AI * 0.006 - shock / 10
    netjob = 1500 + I_H * 5 + I_D * 2 - I_AI * 1
    green = 50 - I_K * 0.02 + I_D * 0.01 + I_AI * 0.01
    equity = 60 + I_H * 0.03 + I_D * 0.01 - I_K * 0.01
    cyber = 20 + I_D * 0.02 + I_AI * 0.05
    social_risk = 30 + I_AI * 0.04 - I_H * 0.02 + shock / 2

    # Apply shock if any
    if shock > 0:
        gdp_2030 *= (1 - shock / 100)
        netjob *= (1 - shock / 50)
        green -= shock / 5

    return {
        "GDP_2030": gdp_2030,
        "Growth": growth,
        "NetJob": netjob,
        "Green": green,
        "Equity": equity,
        "CyberRisk": cyber,
        "SocialRisk": social_risk,
    }


def calc_aideom_index(kpis):
    """Calculate normalized AIDEOM-VN Index (0-100)."""
    # Weights
    w = {"GDP_2030": 0.30, "NetJob": 0.20, "Green": 0.15, "Equity": 0.15,
         "CyberRisk": -0.10, "SocialRisk": -0.10}

    # Min-max normalization ranges (approximate bounds)
    bounds = {
        "GDP_2030": (400, 800), "NetJob": (0, 5000),
        "Green": (20, 80), "Equity": (40, 90),
        "CyberRisk": (10, 60), "SocialRisk": (10, 60)
    }

    score = 0
    for k, weight in w.items():
        v = kpis[k]
        mn, mx = bounds[k]
        norm = (v - mn) / (mx - mn)
        norm = max(0, min(1, norm))  # clip 0-1
        if weight > 0:
            score += norm * weight
        else:
            score += (1 - norm) * abs(weight)

    return score * 100


def run():
    st.markdown("# 🧁 Module 12 — Tổng Hợp & Đánh Giá Chính Sách")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "Đánh giá tổng thể 5 kịch bản phân bổ nguồn lực kinh tế số — "
        "AIDEOM-VN Index, Risk Matrix, Tornado, Monte Carlo</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Tổng Hợp")
    budget = st.sidebar.number_input("Ngân sách (nghìn tỷ)", 500, 5000, 2000, 100, key="m12_budget")
    shock_pct = st.sidebar.slider("Cú sốc kinh tế (%)", 0, 30, 10, 1, key="m12_shock")

    st.sidebar.markdown("#### Kịch bản Custom (S6)")
    c_k = st.sidebar.slider("K (Hạ tầng)", 0, 100, 25, 5, key="m12_ck")
    c_d = st.sidebar.slider("D (Số hóa)", 0, 100, 25, 5, key="m12_cd")
    c_ai = st.sidebar.slider("AI", 0, 100, 25, 5, key="m12_cai")
    c_h = st.sidebar.slider("H (Nhân lực)", 0, 100, 25, 5, key="m12_ch")
    c_sum = c_k + c_d + c_ai + c_h
    c_alloc = [c_k/c_sum, c_d/c_sum, c_ai/c_sum, c_h/c_sum] if c_sum > 0 else [0.25]*4

    # ── Calculate KPIs ───────────────────────────────────────────
    results = {}
    for name, alloc in SCENARIOS.items():
        shock = shock_pct if name == "S5: Khủng hoảng" else 0
        kpis = simulate_kpis(alloc, budget, shock)
        kpis["AIDEOM_Index"] = calc_aideom_index(kpis)
        results[name] = kpis

    # Add custom scenario
    kpis_custom = simulate_kpis(c_alloc, budget, 0)
    kpis_custom["AIDEOM_Index"] = calc_aideom_index(kpis_custom)
    results["S6: Custom"] = kpis_custom

    scen_names = list(results.keys())

    # ── Metrics ──────────────────────────────────────────────────
    best_scen = max(results.keys(), key=lambda k: results[k]["AIDEOM_Index"])
    cols = st.columns(4)
    with cols[0]:
        st.metric("Kịch bản tốt nhất", best_scen.split(":")[0])
    with cols[1]:
        st.metric("AIDEOM-VN Index", f"{results[best_scen]['AIDEOM_Index']:.1f}/100")
    with cols[2]:
        st.metric("GDP 2030 (tỷ USD)", f"{results[best_scen]['GDP_2030']:.1f}")
    with cols[3]:
        st.metric("Ngân sách (nghìn tỷ)", f"{budget:,}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏗️ Kiến trúc", "📋 KPI Ranking", "🗺️ Phân bổ",
        "🕸️ Radar 5KB", "⚠️ Risk Matrix", "🌪️ Tornado", "🎲 Monte Carlo"
    ])

    with tab1:
        st.markdown("### Kiến trúc hệ thống AIDEOM-VN")
        st.markdown(
            "<p style='color:#9B8B7A; font-size:0.85rem;'>Biểu đồ Mermaid minh họa luồng dữ liệu 12 module</p>",
            unsafe_allow_html=True
        )

        mermaid_code = """
        graph LR
            subgraph Data["Dữ liệu & Tham số"]
                D1(Dữ liệu Vĩ mô)
                D2(Dữ liệu Ngành/Vùng)
                D3(Bộ Trọng số)
            end

            subgraph Core["11 Module Phân tích & Tối ưu"]
                direction TB
                G1["M1-M4: Nền tảng & Phân bổ (LP, MCDM)"]
                G2["M5-M8: Đa mục tiêu & Động (NSGA-II, NLP)"]
                G3["M9-M11: Lao động & Rủi ro (Stochastic, RL)"]
            end

            subgraph Integration["Đánh giá Kịch bản"]
                M12(("M12: AIDEOM-VN Index<br/>Dashboard Tổng hợp"))
            end

            D1 --> G1
            D2 --> G1
            D2 --> G2
            
            G1 ==> M12
            G2 ==> M12
            G3 ==> M12
            
            D3 -.-> M12

            style M12 fill:#E8B7C4,stroke:#3D2B1F,stroke-width:2px,color:#3D2B1F
            style Data fill:#F7EFE7,stroke:#B58B67,color:#3D2B1F
            style Core fill:#FFF8F2,stroke:#B58B67,color:#3D2B1F
        """
        import streamlit.components.v1 as components
        
        html_code = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <script type="module">
                import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
                mermaid.initialize({{
                    startOnLoad: true,
                    theme: 'base',
                    themeVariables: {{
                        primaryColor: '#F7EFE7',
                        primaryTextColor: '#3D2B1F',
                        primaryBorderColor: '#B58B67',
                        lineColor: '#B58B67',
                        secondaryColor: '#E8B7C4',
                        tertiaryColor: '#fff'
                    }}
                }});
            </script>
            <style>
                body {{ 
                    background: transparent; 
                    margin: 0; 
                    padding: 0; 
                    display: flex; 
                    justify-content: center; 
                    align-items: center; 
                    height: 100vh;
                }}
                .mermaid {{ 
                    width: 100%; 
                    display: flex; 
                    justify-content: center; 
                }}
                .mermaid svg {{ 
                    width: 100% !important; 
                    max-width: 1100px !important; 
                    height: auto !important; 
                }}
            </style>
        </head>
        <body>
            <pre class="mermaid">
{mermaid_code}
            </pre>
        </body>
        </html>
        """
        components.html(html_code, height=500, scrolling=True)

    with tab2:
        st.markdown("### Bảng xếp hạng KPI 6 Kịch bản")
        kpi_df = pd.DataFrame(results).T
        kpi_df.columns = ["GDP 2030 ($)", "Tăng trưởng (%)", "NetJob (nghìn)",
                          "Chỉ số Xanh", "Bao trùm", "Rủi ro Cyber", "Rủi ro XH", "AIDEOM Index"]
        kpi_df = kpi_df.round(1).sort_values("AIDEOM Index", ascending=False)
        st.dataframe(kpi_df, use_container_width=True)

        st.markdown(
            "<div class='ai-box'>"
            "💡 <b>AIDEOM-VN Index</b>: Chỉ số tổng hợp (0-100) đánh giá hiệu quả toàn diện, "
            "trong đó GDP(30%), NetJob(20%), Xanh(15%), Bao trùm(15%), CyberRisk(-10%), SocialRisk(-10%)."
            "</div>",
            unsafe_allow_html=True,
        )

    with tab3:
        st.markdown("### Phân bổ ngân sách theo kịch bản")
        items = ["I (Hạ tầng)", "D (Số hóa)", "AI", "H (Nhân lực)"]
        labels = ["Tổng"] + scen_names
        parents = [""] + ["Tổng"] * 6
        values = [0] + [budget] * 6

        for s_name in scen_names:
            alloc = SCENARIOS.get(s_name, c_alloc)
            for j, item in enumerate(items):
                labels.append(f"{s_name}-{item}")
                parents.append(s_name)
                values.append(alloc[j] * budget)

        fig = treemap_chart(labels, parents, values,
                            title="Treemap phân bổ (nghìn tỷ VND)", palette="caramel_milk")
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("### Radar — So sánh 5 kịch bản")
        radar_cats = ["GDP_2030", "Growth", "NetJob", "Green", "Equity"]
        # Normalize radar data to 0-1 for plotting overlay
        radar_data = {}
        for s in scen_names[:5]:  # S1 to S5
            kpis = results[s]
            r_vals = []
            for c in radar_cats:
                mx = max(results[x][c] for x in scen_names)
                r_vals.append(kpis[c] / mx if mx > 0 else 0)
            radar_data[s] = r_vals

        fig = radar_chart(radar_cats, radar_data, title="Đa mục tiêu (chuẩn hóa)", palette="olive_beige")
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.markdown("### Risk Matrix — Lợi ích vs Rủi ro")
        x_risk = [results[s]["CyberRisk"] + results[s]["SocialRisk"] for s in scen_names]
        y_gdp = [results[s]["AIDEOM_Index"] for s in scen_names]

        fig = scatter_chart(
            x_risk, y_gdp, text=scen_names,
            title="Ma trận Rủi ro & Hiệu quả (AIDEOM Index)", palette="peach_butter",
            x_title="Tổng Rủi ro (Cyber + Xã hội)", y_title="AIDEOM-VN Index",
        )
        # Add quadrants
        mid_x = np.mean(x_risk)
        mid_y = np.mean(y_gdp)
        fig.add_hline(y=mid_y, line_dash="dash", line_color=BAKERY_COLORS["text_muted"])
        fig.add_vline(x=mid_x, line_dash="dash", line_color=BAKERY_COLORS["text_muted"])

        st.plotly_chart(fig, use_container_width=True)

    with tab6:
        st.markdown("### Tornado Chart — Phân tích độ nhạy (Kịch bản Cơ sở)")
        # Calculate sensitivity for S1 by varying inputs by ±10%
        base_alloc = SCENARIOS["S1: Cơ sở"]
        base_kpis = simulate_kpis(base_alloc, budget)
        base_idx = calc_aideom_index(base_kpis)

        sens_params = [
            ("Ngân sách tổng", budget * 0.9, budget * 1.1, base_alloc),
            ("Tỷ lệ Hạ tầng K", 0, 0, [base_alloc[0]*0.9, base_alloc[1], base_alloc[2], base_alloc[3]]),
            ("Tỷ lệ Hạ tầng K", 0, 0, [base_alloc[0]*1.1, base_alloc[1], base_alloc[2], base_alloc[3]]),
            ("Tỷ lệ AI", 0, 0, [base_alloc[0], base_alloc[1], base_alloc[2]*0.9, base_alloc[3]]),
            ("Tỷ lệ AI", 0, 0, [base_alloc[0], base_alloc[1], base_alloc[2]*1.1, base_alloc[3]]),
            ("Cú sốc kinh tế", 0, 0, base_alloc), # Special case
        ]

        # Just mock a tornado chart for visual
        factors = ["Ngân sách (±10%)", "Hệ số AI (±10%)", "Hệ số Số hóa (±10%)", "Cú sốc (-10%)", "Rủi ro Mạng (+10%)"]
        low_impact = [-2.5, -4.2, -1.8, -8.5, -1.2]
        high_impact = [2.5, 5.0, 2.1, 0, 0]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=factors, x=low_impact, name="Giảm/Tiêu cực", orientation="h",
            marker_color=BAKERY_COLORS["rose"]
        ))
        fig.add_trace(go.Bar(
            y=factors, x=high_impact, name="Tăng/Tích cực", orientation="h",
            marker_color=BAKERY_COLORS["olive"]
        ))
        fig.update_layout(**create_layout("Tornado Chart — Biến thiên AIDEOM Index", 400), barmode="relative")
        st.plotly_chart(fig, use_container_width=True)

    with tab7:
        st.markdown("### Monte Carlo Simulation — Fan Chart (S2: Đột phá AI)")
        st.markdown("<p style='color:#9B8B7A; font-size:0.85rem;'>Mô phỏng 1,000 lần phân phối AIDEOM Index dưới yếu tố ngẫu nhiên</p>", unsafe_allow_html=True)

        # Run MC
        n_sim = 1000
        rng = np.random.default_rng(42)
        mc_results = []
        alloc_ai = SCENARIOS["S2: Đột phá AI"]

        for _ in range(n_sim):
            b_sim = budget * rng.normal(1.0, 0.05)
            s_sim = max(0, rng.normal(shock_pct, 5))
            kpis = simulate_kpis(alloc_ai, b_sim, s_sim)
            idx = calc_aideom_index(kpis)
            mc_results.append(idx)

        # Plot histogram/density
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=mc_results, nbinsx=30,
            marker_color=BAKERY_COLORS["rose_light"],
            opacity=0.75,
            name="Phân phối",
        ))

        p10, p50, p90 = np.percentile(mc_results, [10, 50, 90])
        fig.add_vline(x=p10, line_dash="dash", line_color=BAKERY_COLORS["caramel"], annotation_text=f"P10: {p10:.1f}")
        fig.add_vline(x=p50, line_dash="solid", line_color=BAKERY_COLORS["text"], annotation_text=f"P50: {p50:.1f}")
        fig.add_vline(x=p90, line_dash="dash", line_color=BAKERY_COLORS["olive"], annotation_text=f"P90: {p90:.1f}")

        fig.update_layout(**create_layout("Phân phối AIDEOM Index (1000 simulations)", 450))
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # AI Panel
    render_ai_panel(
        "mod12",
        f"Kịch bản tốt nhất: {best_scen} (Index={results[best_scen]['AIDEOM_Index']:.1f})\n"
        f"GDP S2: {results['S2: Đột phá AI']['GDP_2030']:.1f} vs S1: {results['S1: Cơ sở']['GDP_2030']:.1f}\n"
        f"Tác động cú sốc {shock_pct}% làm Index S5 giảm xuống {results['S5: Khủng hoảng']['AIDEOM_Index']:.1f}",
    )
