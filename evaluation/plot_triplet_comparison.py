import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    base_dir = os.path.abspath(os.path.dirname(__file__))
    
    csv_b03 = os.path.join(base_dir, "metrics_triplet_b03.csv")
    csv_g03 = os.path.join(base_dir, "metrics_triplet_g03.csv")
    csv_b06 = os.path.join(base_dir, "metrics_triplet_b06.csv")
    csv_g06 = os.path.join(base_dir, "metrics_triplet_g06.csv")
    
    if not (os.path.exists(csv_g03) and os.path.exists(csv_g06)):
        print("G2P metrics CSV not found. Running extract_triplet_metrics.py first...")
        import extract_triplet_metrics
        extract_triplet_metrics.main()

    df_b03 = pd.read_csv(csv_b03) if os.path.exists(csv_b03) else pd.read_csv(csv_g03)
    df_g03 = pd.read_csv(csv_g03)
    df_b06 = pd.read_csv(csv_b06) if os.path.exists(csv_b06) else pd.read_csv(csv_g06)
    df_g06 = pd.read_csv(csv_g06)
    
    # 10-round moving averages
    w = 10
    for df in [df_b03, df_g03, df_b06, df_g06]:
        df['att_ma'] = df['att'].rolling(w, min_periods=1).mean()
        df['comp_ma'] = df['completion_rate'].rolling(w, min_periods=1).mean()
        df['stuck_ma'] = df['stuck'].rolling(w, min_periods=1).mean()
        df['queue_ma'] = df['end_queue'].rolling(w, min_periods=1).mean()

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 3 rows x 2 columns (Left: 0.3 Flow, Right: 0.6 Flow)
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), dpi=150, sharex=True)
    fig.patch.set_facecolor('#0f172a') # modern dark theme
    
    for ax in axes.flat:
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#94a3b8', labelsize=10)
        ax.xaxis.label.set_color('#e2e8f0')
        ax.yaxis.label.set_color('#e2e8f0')
        ax.title.set_color('#f8fafc')
        ax.grid(color='#334155', linestyle='--', alpha=0.6)
        for spine in ax.spines.values():
            spine.set_color('#475569')

    # Color palette
    c_base = '#f43f5e'  # vibrant rose for baseline
    c_g2p = '#10b981'   # emerald green for G2P
    c_base_light = '#fda4af'
    c_g2p_light = '#6ee7b7'

    # ================= ROW 1: ATT =================
    # Left: 0.3 Flow ATT
    ax_att_03 = axes[0, 0]
    ax_att_03.plot(df_b03['round'], df_b03['att'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_att_03.plot(df_b03['round'], df_b03['att_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight (10-ep MA)')
    ax_att_03.plot(df_g03['round'], df_g03['att'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_att_03.plot(df_g03['round'], df_g03['att_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN (10-ep MA)')
    ax_att_03.set_ylabel('Average Travel Time (s)', fontsize=11, fontweight='bold')
    ax_att_03.set_title('0.3 Flow (Volume 300) — Average Travel Time', fontsize=12, fontweight='bold', pad=8)
    ax_att_03.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')
    ax_att_03.annotate('Early Epoch Artifact\n(Only lucky arterial cars counted)', 
                       xy=(0, df_g03['att'].iloc[0]), xytext=(20, 25),
                       color='#fbbf24', fontsize=9, fontweight='bold',
                       arrowprops=dict(arrowstyle="->", color='#fbbf24', lw=1.5))

    # Right: 0.6 Flow ATT
    ax_att_06 = axes[0, 1]
    ax_att_06.plot(df_b06['round'], df_b06['att'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_att_06.plot(df_b06['round'], df_b06['att_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight')
    ax_att_06.plot(df_g06['round'], df_g06['att'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_att_06.plot(df_g06['round'], df_g06['att_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN')
    ax_att_06.set_ylabel('Average Travel Time (s)', fontsize=11, fontweight='bold')
    ax_att_06.set_title('0.6 Flow (Dense) — Average Travel Time', fontsize=12, fontweight='bold', pad=8)
    ax_att_06.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')
    if len(df_g06) > 5:
        ax_att_06.annotate('Early Epoch Artifact\n(42s ATT but 66% cars starved)', 
                           xy=(5, df_g06['att'].iloc[5]), xytext=(25, 20),
                           color='#fbbf24', fontsize=9, fontweight='bold',
                           arrowprops=dict(arrowstyle="->", color='#fbbf24', lw=1.5))

    # ================= ROW 2: COMPLETION RATE (%) =================
    # Left: 0.3 Flow Completion Rate
    ax_comp_03 = axes[1, 0]
    ax_comp_03.plot(df_b03['round'], df_b03['completion_rate'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_comp_03.plot(df_b03['round'], df_b03['comp_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight')
    ax_comp_03.plot(df_g03['round'], df_g03['completion_rate'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_comp_03.plot(df_g03['round'], df_g03['comp_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN')
    ax_comp_03.set_ylabel('Completion Rate (%)', fontsize=11, fontweight='bold')
    ax_comp_03.set_title('0.3 Flow — Network Completion Rate (Higher is Better)', fontsize=12, fontweight='bold', pad=8)
    if len(df_g03) > 0:
        ax_comp_03.annotate('R0: Only 35.5% completed!\n(Explains low ATT)', 
                            xy=(0, df_g03['completion_rate'].iloc[0]), xytext=(20, 20),
                            color='#38bdf8', fontsize=9, fontweight='bold',
                            arrowprops=dict(arrowstyle="->", color='#38bdf8', lw=1.5))

    # Right: 0.6 Flow Completion Rate
    ax_comp_06 = axes[1, 1]
    ax_comp_06.plot(df_b06['round'], df_b06['completion_rate'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_comp_06.plot(df_b06['round'], df_b06['comp_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight')
    ax_comp_06.plot(df_g06['round'], df_g06['completion_rate'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_comp_06.plot(df_g06['round'], df_g06['comp_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN')
    ax_comp_06.set_ylabel('Completion Rate (%)', fontsize=11, fontweight='bold')
    ax_comp_06.set_title('0.6 Flow — Network Completion Rate (Higher is Better)', fontsize=12, fontweight='bold', pad=8)
    if len(df_g06) > 5:
        ax_comp_06.annotate('R0-R5: Only 33-35% completed!\nRL learns to reach 87.1%', 
                            xy=(5, df_g06['completion_rate'].iloc[5]), xytext=(25, 20),
                            color='#38bdf8', fontsize=9, fontweight='bold',
                            arrowprops=dict(arrowstyle="->", color='#38bdf8', lw=1.5))

    # ================= ROW 3: STUCK / TRAPPED CARS =================
    # Left: 0.3 Flow Stuck Vehicles
    ax_stuck_03 = axes[2, 0]
    ax_stuck_03.plot(df_b03['round'], df_b03['stuck'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_stuck_03.plot(df_b03['round'], df_b03['stuck_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight')
    ax_stuck_03.plot(df_g03['round'], df_g03['stuck'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_stuck_03.plot(df_g03['round'], df_g03['stuck_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN')
    ax_stuck_03.set_xlabel('Training Round (Episode)', fontsize=11, fontweight='bold')
    ax_stuck_03.set_ylabel('Trapped Vehicles Count', fontsize=11, fontweight='bold')
    ax_stuck_03.set_title('0.3 Flow — Trapped Vehicles (Lower is Better)', fontsize=12, fontweight='bold', pad=8)
    if len(df_g03) > 0:
        ax_stuck_03.annotate('R0: ~1,930 cars trapped!\n(Starvation on side streets)', 
                             xy=(0, df_g03['stuck'].iloc[0]), xytext=(20, -40),
                             color='#f87171', fontsize=9, fontweight='bold',
                             arrowprops=dict(arrowstyle="->", color='#f87171', lw=1.5))

    # Right: 0.6 Flow Stuck Vehicles
    ax_stuck_06 = axes[2, 1]
    ax_stuck_06.plot(df_b06['round'], df_b06['stuck'], color=c_base_light, alpha=0.3, linewidth=1)
    ax_stuck_06.plot(df_b06['round'], df_b06['stuck_ma'], color=c_base, linewidth=2.5, label='Baseline PressLight')
    ax_stuck_06.plot(df_g06['round'], df_g06['stuck'], color=c_g2p_light, alpha=0.3, linewidth=1)
    ax_stuck_06.plot(df_g06['round'], df_g06['stuck_ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN')
    ax_stuck_06.set_xlabel('Training Round (Episode)', fontsize=11, fontweight='bold')
    ax_stuck_06.set_ylabel('Trapped Vehicles Count', fontsize=11, fontweight='bold')
    ax_stuck_06.set_title('0.6 Flow — Trapped Vehicles (Lower is Better)', fontsize=12, fontweight='bold', pad=8)
    if len(df_g06) > 5:
        ax_stuck_06.annotate('R0-R5: ~1,940 cars trapped!\nReduced to 387 by R199', 
                             xy=(5, df_g06['stuck'].iloc[5]), xytext=(25, -40),
                             color='#f87171', fontsize=9, fontweight='bold',
                             arrowprops=dict(arrowstyle="->", color='#f87171', lw=1.5))

    plt.tight_layout(pad=2.5)
    
    out_png = os.path.join(base_dir, "triplet_metrics_comparison.png")
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    print("Saved triplet graph to:", out_png)

if __name__ == "__main__":
    main()
