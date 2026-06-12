"""AIDEOM-VN — Dashboard Phân tích & Tối ưu hóa Kinh tế số Việt Nam."""
import streamlit as st
from pathlib import Path

# ── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="AIDEOM-VN | Kinh tế số Việt Nam",
    layout="wide",
    page_icon="🧁",
    initial_sidebar_state="expanded",
)

# ── Load CSS ─────────────────────────────────────────────────────
css_path = Path(__file__).parent / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Module Registry ──────────────────────────────────────────────
MODULES = {
    "🏠 Trang chủ": "home",
    "📈 M1 — Cobb-Douglas": "mod01",
    "📊 M2 — LP Đơn Giản": "mod02",
    "🏆 M3 — MCDM (WSM)": "mod03",
    "🗺️ M4 — LP Đa Vùng": "mod04",
    "🎒 M5 — MIP Knapsack": "mod05",
    "🎯 M6 — TOPSIS": "mod06",
    "🌐 M7 — NSGA-II Pareto": "mod07",
    "⚡ M8 — Tối Ưu Động": "mod08",
    "👷 M9 — Mô Phỏng Lao Động": "mod09",
    "🎲 M10 — Stochastic LP": "mod10",
    "🤖 M11 — Q-Learning": "mod11",
    "🧩 M12 — Tổng Hợp": "mod12",
}

# ── Sidebar ──────────────────────────────────────────────────────
st.sidebar.markdown(
    "<div style='text-align:center; padding: 1rem 0;'>"
    "<span class='floating-icon' style='font-size:2.5rem;'>🧁</span>"
    "</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    "<h2 style='text-align:center; font-size:1.1rem; margin:0;'>AIDEOM-VN</h2>"
    "<p style='text-align:center; color:#9B8B7A; font-size:0.75rem; margin-top:0.2rem;'>"
    "Kinh tế số Việt Nam</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

page = st.sidebar.selectbox("Chọn Module", list(MODULES.keys()), key="nav")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<p style='text-align:center; font-size:0.7rem; color:#9B8B7A;'>"
    "© 2025 AIDEOM-VN<br>Luxury Bakery Dashboard</p>",
    unsafe_allow_html=True,
)


# ── Routing ──────────────────────────────────────────────────────
def show_home():
    """Render the home page with module cards."""
    st.markdown(
        "<div style='text-align:center; margin: 1rem 0 0.5rem;'>"
        "<span class='floating-icon' style='font-size:3rem;'>🧁</span> "
        "<span class='floating-icon' style='font-size:2.5rem;'>🍩</span> "
        "<span class='floating-icon' style='font-size:2.8rem;'>🥐</span> "
        "<span class='floating-icon' style='font-size:2.3rem;'>🍪</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("# AIDEOM-VN — Phân Tích & Tối Ưu Hóa Kinh Tế Số Việt Nam")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem; text-align: center; max-width: 700px; margin: 0 auto 2rem;'>"
        "Dashboard đa module ứng dụng Toán tối ưu & AI vào phân tích chính sách kinh tế số — "
        "Dữ liệu thực 2020-2025 từ GSO/MoST</p>",
        unsafe_allow_html=True,
    )

    # Module cards data
    cards = [
        ("📈", "Module 1", "Cobb-Douglas Mở Rộng", "Hàm sản xuất Y = f(K,L,D,AI,H), TFP, dự báo 2030"),
        ("📊", "Module 2", "LP Đơn Giản", "Tối ưu phân bổ ngân sách chuyển đổi số — PuLP CBC"),
        ("🏆", "Module 3", "MCDM — WSM", "Xếp hạng ưu tiên 10 ngành kinh tế theo 7 tiêu chí"),
        ("🗺️", "Module 4", "LP Đa Vùng", "Phân bổ ngân sách 6 vùng + ràng buộc công bằng"),
        ("🎒", "Module 5", "MIP Knapsack", "Lựa chọn danh mục 15 dự án đầu tư công — 0/1"),
        ("🎯", "Module 6", "TOPSIS", "Xếp hạng 6 vùng theo phương pháp TOPSIS — Entropy"),
        ("🌐", "Module 7", "NSGA-II Pareto", "Tối ưu đa mục tiêu — 4 objectives, 24 biến"),
        ("⚡", "Module 8", "Tối Ưu Động", "NLP 40 biến — max Welfare 2026-2035 + cú sốc"),
        ("👷", "Module 9", "Mô Phỏng Lao Động", "NetJob = NewJob + Upgrade - Displaced (8 ngành)"),
        ("🎲", "Module 10", "Stochastic LP", "Two-stage SP — EVPI & VSS (4 kịch bản)"),
        ("🤖", "Module 11", "Q-Learning", "MDP 81 states × 5 actions — Chính sách tối ưu"),
        ("🧩", "Module 12", "Đồ Án Tổng Hợp", "5 kịch bản + AIDEOM-VN Index + Monte Carlo"),
    ]

    # Render cards in 4-column grid
    for row_start in range(0, 12, 4):
        cols = st.columns(4)
        for i, col in enumerate(cols):
            idx = row_start + i
            if idx < len(cards):
                icon, label, title, desc = cards[idx]
                with col:
                    st.markdown(
                        f"<div class='bakery-card'>"
                        f"<div class='card-icon'>{icon}</div>"
                        f"<div class='card-label'>{label}</div>"
                        f"<div class='card-title'>{title}</div>"
                        f"<div class='card-desc'>{desc}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # Footer
    st.markdown(
        "<div class='footer'>"
        "<span class='floating-icon'>🧁</span> "
        "AIDEOM-VN Dashboard — Luxury Bakery Pastel Edition "
        "<span class='floating-icon'>🧁</span><br>"
        "Dữ liệu: GSO, MoST, World Bank | "
        "Chính sách: NQ57, QĐ749, QĐ127, QĐ411, NQ81"
        "</div>",
        unsafe_allow_html=True,
    )


# ── Page Dispatch ────────────────────────────────────────────────
page_key = MODULES[page]

if page_key == "home":
    show_home()
elif page_key == "mod01":
    from modules.mod01_production import run; run()
elif page_key == "mod02":
    from modules.mod02_lp_simple import run; run()
elif page_key == "mod03":
    from modules.mod03_mcdm import run; run()
elif page_key == "mod04":
    from modules.mod04_lp_regions import run; run()
elif page_key == "mod05":
    from modules.mod05_knapsack import run; run()
elif page_key == "mod06":
    from modules.mod06_topsis import run; run()
elif page_key == "mod07":
    from modules.mod07_nsga2 import run; run()
elif page_key == "mod08":
    from modules.mod08_dynamic import run; run()
elif page_key == "mod09":
    from modules.mod09_labor import run; run()
elif page_key == "mod10":
    from modules.mod10_stochastic import run; run()
elif page_key == "mod11":
    from modules.mod11_qlearning import run; run()
elif page_key == "mod12":
    from modules.mod12_integration import run; run()
