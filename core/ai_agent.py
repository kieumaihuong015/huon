"""AI Agent module — Gemini wrapper for policy analysis."""
import os
import streamlit as st

# ── Policy context for all prompts ───────────────────────────────
POLICY_CONTEXT = """
Bối cảnh chính sách Việt Nam:
• NQ 57-NQ/TW (12/2024): Đột phá KH-CN, AI, chuyển đổi số quốc gia; mục tiêu 2030 Top 3 ĐNA về AI, KTS >30% GDP
• QĐ 749/QĐ-TTg (06/2020): Chương trình Chuyển đổi số Quốc gia đến 2025, định hướng đến 2030
• QĐ 127/QĐ-TTg (01/2021): Chiến lược Trí tuệ Nhân tạo quốc gia đến 2030
• QĐ 411/QĐ-TTg (03/2022): Chiến lược quốc gia phát triển kinh tế số và xã hội số đến 2025, tầm nhìn 2030
• NQ 81/2023/QH15: Quy hoạch tổng thể quốc gia thời kỳ 2021-2030, tầm nhìn đến 2050
• Cam kết COP26: Việt Nam đạt phát thải ròng bằng 0 vào năm 2050
"""


def get_client():
    """Initialize Gemini client from API key."""
    try:
        import google.generativeai as genai
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-2.5-flash")
    except ImportError:
        return None


def analyze_result(module_name: str, results_summary: str, extra_context: str = "") -> str:
    """Send analysis request to Gemini and return markdown response."""
    client = get_client()
    if client is None:
        return "⚠️ Chưa cấu hình Gemini API Key. Vui lòng thêm `GEMINI_API_KEY` vào file `.env`."

    prompt = f"""
Bạn là chuyên gia phân tích chính sách kinh tế số Việt Nam. Hãy phân tích kết quả sau đây:

{POLICY_CONTEXT}

## Module: {module_name}

## Kết quả phân tích:
{results_summary}

{extra_context}

Hãy đưa ra phân tích chi tiết gồm:
1. Đánh giá kết quả trong bối cảnh chính sách Việt Nam
2. So sánh với mục tiêu các Nghị quyết/Quyết định liên quan
3. Khuyến nghị chính sách cụ thể
4. Rủi ro và thách thức cần lưu ý

Trả lời bằng tiếng Việt, format Markdown, 3-5 đoạn.
"""
    try:
        response = client.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"⚠️ Lỗi khi gọi Gemini API: {str(e)}"


def render_ai_panel(module_name: str, results_summary: str, extra_context: str = ""):
    """Render AI analysis expander panel in the UI."""
    with st.expander("🤖 Phân tích AI (Gemini)", expanded=False):
        st.markdown(
            "<p style='color: #9B8B7A; font-size: 0.85rem;'>"
            "Nhấn nút bên dưới để nhận phân tích chính sách từ AI</p>",
            unsafe_allow_html=True,
        )
        key = f"ai_{module_name}"
        if st.button("🧁 Chạy phân tích AI", key=f"btn_{key}"):
            with st.spinner("Đang phân tích..."):
                result = analyze_result(module_name, results_summary, extra_context)
            st.session_state[key] = result
        if key in st.session_state:
            st.markdown(
                f"<div class='ai-box'>{st.session_state[key]}</div>",
                unsafe_allow_html=True,
            )
