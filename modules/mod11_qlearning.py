"""Module 11 — Q-Learning (RL) — Chính sách tối ưu kinh tế số."""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.visualization import (
    BAKERY_COLORS, PALETTES, create_layout,
    bar_chart, line_chart,
)
from core.ai_agent import render_ai_panel


# ── MDP Configuration ────────────────────────────────────────────
ACTIONS = {
    0: ("Truyền thống", [0.70, 0.10, 0.10, 0.10]),
    1: ("Cân bằng", [0.40, 0.25, 0.15, 0.20]),
    2: ("Số hóa nhanh", [0.25, 0.45, 0.15, 0.15]),
    3: ("AI dẫn dắt", [0.20, 0.20, 0.45, 0.15]),
    4: ("Bao trùm", [0.30, 0.20, 0.10, 0.40]),
}

ANNUAL_BUDGET = 1000  # nghìn tỷ/năm
T_EPISODE = 10
N_STATES = 81  # 3^4


def state_to_idx(s):
    return s[0] * 27 + s[1] * 9 + s[2] * 3 + s[3]


def idx_to_state(idx):
    s3 = idx % 3
    idx //= 3
    s2 = idx % 3
    idx //= 3
    s1 = idx % 3
    idx //= 3
    s0 = idx % 3
    return [s0, s1, s2, s3]


def simulate_step(state, action, rng):
    """Simulate one step of the MDP."""
    alloc = ACTIONS[action][1]
    I_K = ANNUAL_BUDGET * alloc[0]
    I_D = ANNUAL_BUDGET * alloc[1]
    I_AI = ANNUAL_BUDGET * alloc[2]
    I_H = ANNUAL_BUDGET * alloc[3]

    # Stochastic outcomes
    dGDP = 5.0 + I_K * 0.002 + I_D * 0.003 + I_AI * 0.004 + rng.normal(0, 0.5)
    D = 20 + I_D * 0.08 + state[1] * 10 + rng.normal(0, 2)
    AI_cap = 80 + I_AI * 0.5 + state[2] * 100 + rng.normal(0, 10)
    dUnemploy = 2.0 - I_H * 0.003 - I_D * 0.001 + I_AI * 0.002 + rng.normal(0, 0.3)

    # Reward components
    cyber_risk = 0.3 * I_AI / ANNUAL_BUDGET + rng.uniform(0, 0.1)
    emission = 0.2 * I_K / ANNUAL_BUDGET + rng.uniform(0, 0.05)
    R = 0.40 * dGDP - 0.25 * max(0, dUnemploy) - 0.20 * cyber_risk - 0.15 * emission

    # Next state
    ns = [0, 0, 0, 0]
    ns[0] = 0 if dGDP < 5.5 else (2 if dGDP > 7.0 else 1)
    ns[1] = 0 if D < 30 else (2 if D > 50 else 1)
    ns[2] = 0 if AI_cap < 150 else (2 if AI_cap > 300 else 1)
    ns[3] = 0 if dUnemploy < 0 else (2 if dUnemploy > 1.5 else 1)

    return ns, R


def train_q_learning(alpha, gamma, n_episodes, eps_start, eps_end, eps_decay_episodes):
    """Train Q-Learning agent."""
    rng = np.random.default_rng(42)
    Q = np.zeros((N_STATES, 5))
    rewards_history = []

    for ep in range(n_episodes):
        # Epsilon decay
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / eps_decay_episodes)
        state = [1, 1, 0, 1]  # Medium starting state
        total_reward = 0

        for t in range(T_EPISODE):
            s_idx = state_to_idx(state)
            # Epsilon-greedy
            if rng.random() < eps:
                action = rng.integers(5)
            else:
                action = int(np.argmax(Q[s_idx]))

            next_state, reward = simulate_step(state, action, rng)
            ns_idx = state_to_idx(next_state)

            # Q-update
            Q[s_idx, action] += alpha * (reward + gamma * np.max(Q[ns_idx]) - Q[s_idx, action])

            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)

    return Q, rewards_history


def run():
    st.markdown("# 🧁 Module 11 — Q-Learning (Reinforcement Learning)")
    st.markdown(
        "<p style='color: #9B8B7A; font-size: 0.95rem;'>"
        "MDP 81 states × 5 actions — Tìm chính sách phân bổ ngân sách tối ưu "
        "bằng Q-Learning (ε-greedy)</p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Q-Learning")
    alpha = st.sidebar.slider("α (Learning rate)", 0.01, 0.5, 0.10, 0.01, key="m11_alpha")
    gamma = st.sidebar.slider("γ (Discount)", 0.80, 0.99, 0.95, 0.01, key="m11_gamma")
    n_episodes = st.sidebar.slider("Số episodes", 1000, 20000, 10000, 1000, key="m11_ep")
    eps_decay = st.sidebar.slider("ε-decay episodes", 1000, 10000, 5000, 500, key="m11_decay")

    # ── Train ────────────────────────────────────────────────────
    cache_key = f"m11_{alpha}_{gamma}_{n_episodes}_{eps_decay}"
    if cache_key not in st.session_state:
        with st.spinner("🧁 Đang huấn luyện Q-Learning..."):
            Q, rewards = train_q_learning(alpha, gamma, n_episodes, 1.0, 0.05, eps_decay)
            st.session_state[cache_key] = (Q, rewards)

    Q, rewards = st.session_state[cache_key]

    # Moving average
    window = min(100, len(rewards) // 10)
    ma_rewards = pd.Series(rewards).rolling(window).mean().tolist()

    # Best policy per action
    policy_counts = np.zeros(5)
    for s in range(N_STATES):
        best_a = np.argmax(Q[s])
        policy_counts[best_a] += 1

    # Metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Reward cuối", f"{np.mean(rewards[-100:]):.2f}")
    with cols[1]:
        best_overall = int(policy_counts.argmax())
        st.metric("Chính sách phổ biến", ACTIONS[best_overall][0])
    with cols[2]:
        st.metric("Tổng episodes", f"{n_episodes:,}")
    with cols[3]:
        convergence = np.mean(rewards[-500:]) - np.mean(rewards[:500])
        st.metric("Cải thiện", f"+{convergence:.2f}")

    # ── Tabs ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📈 Learning Curve", "📊 So Sánh Chính Sách", "📋 Bảng Hành Vi"
    ])

    with tab1:
        st.markdown("### Learning Curve (Moving Average)")
        x_ep = list(range(len(ma_rewards)))
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_ep, y=rewards, name="Reward/episode", mode="lines",
            line=dict(color=BAKERY_COLORS["nude"], width=0.5), opacity=0.3,
        ))
        fig.add_trace(go.Scatter(
            x=x_ep, y=ma_rewards, name=f"MA({window})", mode="lines",
            line=dict(color=PALETTES["olive_beige"][0], width=2.5),
        ))
        fig.update_layout(**create_layout(f"Total Reward per Episode (MA window={window})", 450))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### So sánh chính sách — Tần suất được chọn")
        action_names = [ACTIONS[a][0] for a in range(5)]
        fig = bar_chart(
            action_names, policy_counts.tolist(),
            title="Số states chọn mỗi chính sách", palette="rose_cream",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Policy trajectory simulation
        st.markdown("### Policy Trajectory — 2026-2035")
        rng = np.random.default_rng(42)
        state = [1, 1, 0, 1]
        trajectory = []
        for t in range(T_EPISODE):
            s_idx = state_to_idx(state)
            action = int(np.argmax(Q[s_idx]))
            next_state, reward = simulate_step(state, action, rng)
            trajectory.append({
                "Năm": 2026 + t,
                "State": str(state),
                "Action": ACTIONS[action][0],
                "Phân bổ K/D/AI/H": f"{ACTIONS[action][1]}",
                "Reward": round(reward, 2),
            })
            state = next_state

        traj_df = pd.DataFrame(trajectory)

        # Timeline chart
        traj_actions = [t["Action"] for t in trajectory]
        action_to_num = {name: i for i, name in enumerate(action_names)}
        traj_nums = [action_to_num.get(a, 0) for a in traj_actions]

        fig2 = go.Figure()
        colors = PALETTES["caramel_milk"]
        for i, t in enumerate(trajectory):
            fig2.add_trace(go.Scatter(
                x=[t["Năm"]], y=[traj_nums[i]], mode="markers+text",
                marker=dict(size=20, color=colors[traj_nums[i] % len(colors)],
                            line=dict(width=2, color="white")),
                text=[t["Action"][:3]], textposition="top center",
                textfont=dict(size=8),
                showlegend=False,
            ))
        # Connect with lines
        fig2.add_trace(go.Scatter(
            x=[t["Năm"] for t in trajectory], y=traj_nums,
            mode="lines", line=dict(color=BAKERY_COLORS["nude"], width=1.5, dash="dot"),
            showlegend=False,
        ))
        layout = create_layout("Policy Trajectory 2026-2035", 350)
        layout["yaxis"]["tickmode"] = "array"
        layout["yaxis"]["tickvals"] = list(range(5))
        layout["yaxis"]["ticktext"] = action_names
        fig2.update_layout(**layout)
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(traj_df, use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("### Hành vi tại 4 trạng thái đặc biệt")
        special_states = [
            ([0, 0, 0, 0], "Khủng hoảng toàn diện"),
            ([2, 2, 2, 0], "Kinh tế tốt, thất nghiệp thấp"),
            ([1, 0, 0, 2], "Trung bình, thất nghiệp cao"),
            ([0, 2, 2, 1], "GDP thấp, Số hóa & AI cao"),
        ]

        rows = []
        for state, desc in special_states:
            s_idx = state_to_idx(state)
            best_a = int(np.argmax(Q[s_idx]))
            q_vals = Q[s_idx]
            rows.append({
                "Trạng thái": str(state),
                "Mô tả": desc,
                "Chính sách tối ưu": ACTIONS[best_a][0],
                "Q(best)": round(q_vals[best_a], 2),
                "Q(all)": ", ".join(f"{q:.1f}" for q in q_vals),
            })

        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown(
            "<div class='ai-box'>"
            "💡 <b>Diễn giải state</b>: [GDP growth, Digital, AI capacity, Unemployment]<br>"
            "• 0 = Thấp | 1 = Trung bình | 2 = Cao<br>"
            "• Agent học cách chọn chính sách phù hợp với từng tình huống kinh tế"
            "</div>",
            unsafe_allow_html=True,
        )

    # AI Panel
    render_ai_panel(
        "mod11",
        f"Chính sách phổ biến: {ACTIONS[best_overall][0]}\n"
        f"Reward trung bình cuối: {np.mean(rewards[-100:]):.2f}\n"
        f"Episodes: {n_episodes}, α={alpha}, γ={gamma}",
    )
