"""Data loader module — cached CSV readers and hard-coded arrays."""
import streamlit as st
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

# ── Hard-coded arrays (MoST/GSO) ────────────────────────────────
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
K = [16500, 17800, 19600, 21300, 23500, 25900]   # Vốn tích lũy (nghìn tỷ VND)
L = [53.6, 50.5, 51.7, 52.4, 52.9, 53.4]          # Lao động (triệu người)
D = [12.0, 12.7, 14.3, 16.5, 18.3, 19.5]           # KTS/GDP (%)
AI_FIRMS = [55.6, 60.2, 65.4, 67.0, 73.8, 80.1]    # DN công nghệ số (nghìn)
H = [24.1, 26.1, 26.2, 27.0, 28.4, 29.2]           # LĐ qua đào tạo (%)

# ── CSV Loaders ──────────────────────────────────────────────────
@st.cache_data
def load_macro() -> pd.DataFrame:
    """Load macro indicators 2020-2025 (6 rows × 19 cols)."""
    return pd.read_csv(DATA_DIR / "vietnam_macro_2020_2025.csv").dropna(how="all")

@st.cache_data
def load_sectors() -> pd.DataFrame:
    """Load sector data 2024 (10 rows × 14 cols)."""
    return pd.read_csv(DATA_DIR / "vietnam_sectors_2024.csv").dropna(how="all")

@st.cache_data
def load_regions() -> pd.DataFrame:
    """Load region data 2024 (6 rows × 15 cols)."""
    return pd.read_csv(DATA_DIR / "vietnam_regions_2024.csv").dropna(how="all")

@st.cache_data
def load_priorities() -> pd.DataFrame:
    """Load policy priorities (5 rows × 10 cols)."""
    return pd.read_csv(DATA_DIR / "vietnam_priorities.csv").dropna(how="all")
