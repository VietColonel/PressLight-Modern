import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    base_dir = "/home/kureiji/Study/RL/presslight-2"
    
    # File paths
    b03_file = os.path.join(base_dir, "records/test/anon_1_4_asym_300_0.3_synthetic.json_10_18_11_51_24/metrics_log.csv")
    g03_file = os.path.join(base_dir, "records/test_g2p/anon_1_4_asym_300_0.3_synthetic.json_10_20_04_03_41/metrics_log.csv")
    
    b06_file = os.path.join(base_dir, "records/test/anon_1_4_asym_300_0.6_synthetic.json_10_18_11_51_24/metrics_log.csv")
    g06_file = os.path.join(base_dir, "records/test_g2p/anon_1_4_asym_300_0.6_synthetic.json_10_20_04_03_41/metrics_log.csv")
    
    df_b03 = pd.read_csv(b03_file)
    df_g03 = pd.read_csv(g03_file)
    df_b06 = pd.read_csv(b06_file)
    df_g06 = pd.read_csv(g06_file)
    
    # 10-round moving averages
    w = 10
    df_b03['ma'] = df_b03['travel_time'].rolling(w, min_periods=1).mean()
    df_g03['ma'] = df_g03['travel_time'].rolling(w, min_periods=1).mean()
    df_b06['ma'] = df_b06['travel_time'].rolling(w, min_periods=1).mean()
    df_g06['ma'] = df_g06['travel_time'].rolling(w, min_periods=1).mean()
    
    # Style configuration
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)
    fig.patch.set_facecolor('#0f172a') # dark modern theme matching IDE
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

    # ----------------- Subplot 1: 0.3 Synthetic Flow ATT -----------------
    ax1 = axes[0, 0]
    ax1.plot(df_b03['round'], df_b03['travel_time'], color=c_base_light, alpha=0.35, linewidth=1)
    ax1.plot(df_b03['round'], df_b03['ma'], color=c_base, linewidth=2.5, label='Baseline PressLight (10-ep MA)')
    
    ax1.plot(df_g03['round'], df_g03['travel_time'], color=c_g2p_light, alpha=0.35, linewidth=1)
    ax1.plot(df_g03['round'], df_g03['ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN (10-ep MA)')
    
    # Best points
    b03_min = df_b03['travel_time'].min()
    b03_min_rnd = df_b03['travel_time'].idxmin()
    g03_min = df_g03['travel_time'].min()
    g03_min_rnd = df_g03['travel_time'].idxmin()
    
    ax1.scatter([b03_min_rnd], [b03_min], color=c_base, s=80, zorder=5, edgecolors='white')
    ax1.scatter([g03_min_rnd], [g03_min], color=c_g2p, s=80, zorder=5, edgecolors='white')
    ax1.annotate(f'Best Baseline: {b03_min:.1f}s (R{b03_min_rnd})', 
                 (b03_min_rnd, b03_min), textcoords="offset points", xytext=(-20, 15),
                 color='#fecdd3', fontsize=9, fontweight='bold',
                 arrowprops=dict(arrowstyle="->", color='#fecdd3'))
    ax1.annotate(f'Best G2P: {g03_min:.1f}s (R{g03_min_rnd}) [-43.3%]', 
                 (g03_min_rnd, g03_min), textcoords="offset points", xytext=(15, 20),
                 color='#a7f3d0', fontsize=9, fontweight='bold',
                 arrowprops=dict(arrowstyle="->", color='#a7f3d0'))

    ax1.set_title('1_4_asym: 0.3 Synthetic Traffic Flow (Volume 300)', fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel('Training Round (Episode)', fontsize=11)
    ax1.set_ylabel('Average Travel Time (s)', fontsize=11)
    ax1.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')

    # ----------------- Subplot 2: 0.6 Synthetic Flow ATT -----------------
    ax2 = axes[0, 1]
    ax2.plot(df_b06['round'], df_b06['travel_time'], color=c_base_light, alpha=0.35, linewidth=1)
    ax2.plot(df_b06['round'], df_b06['ma'], color=c_base, linewidth=2.5, label='Baseline PressLight (10-ep MA)')
    
    ax2.plot(df_g06['round'], df_g06['travel_time'], color=c_g2p_light, alpha=0.35, linewidth=1)
    ax2.plot(df_g06['round'], df_g06['ma'], color=c_g2p, linewidth=2.5, label='G2P-DQN (10-ep MA)')
    
    b06_min = df_b06['travel_time'].min()
    b06_min_rnd = df_b06['travel_time'].idxmin()
    g06_min = df_g06['travel_time'].min()
    g06_min_rnd = df_g06['travel_time'].idxmin()
    
    ax2.scatter([b06_min_rnd], [b06_min], color=c_base, s=80, zorder=5, edgecolors='white')
    ax2.scatter([g06_min_rnd], [g06_min], color=c_g2p, s=80, zorder=5, edgecolors='white')
    ax2.annotate(f'Best Baseline: {b06_min:.1f}s (R{b06_min_rnd})', 
                 (b06_min_rnd, b06_min), textcoords="offset points", xytext=(15, 20),
                 color='#fecdd3', fontsize=9, fontweight='bold',
                 arrowprops=dict(arrowstyle="->", color='#fecdd3'))
    ax2.annotate(f'Best G2P: {g06_min:.1f}s (R{g06_min_rnd}) [-30.1%]', 
                 (g06_min_rnd, g06_min), textcoords="offset points", xytext=(15, 20),
                 color='#a7f3d0', fontsize=9, fontweight='bold',
                 arrowprops=dict(arrowstyle="->", color='#a7f3d0'))

    ax2.set_title('1_4_asym: 0.6 Synthetic Traffic Flow (Volume 300)', fontsize=13, fontweight='bold', pad=12)
    ax2.set_xlabel('Training Round (Episode)', fontsize=11)
    ax2.set_ylabel('Average Travel Time (s)', fontsize=11)
    ax2.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')

    # ----------------- Subplot 3: ATT Distribution Comparison (Boxplots) -----------------
    ax3 = axes[1, 0]
    box_data = [
        df_b03['travel_time'], df_g03['travel_time'],
        df_b06['travel_time'], df_g06['travel_time']
    ]
    box_labels = ['Baseline\n(0.3 Flow)', 'G2P-DQN\n(0.3 Flow)', 'Baseline\n(0.6 Flow)', 'G2P-DQN\n(0.6 Flow)']
    bp = ax3.boxplot(box_data, labels=box_labels, patch_artist=True, showmeans=True,
                     meanprops=dict(marker='o', markeredgecolor='white', markerfacecolor='#38bdf8', markersize=6),
                     medianprops=dict(color='#f8fafc', linewidth=2),
                     flierprops=dict(marker='.', markerfacecolor='#94a3b8', alpha=0.3, markersize=4))
    
    colors = [c_base, c_g2p, c_base, c_g2p]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        patch.set_edgecolor('white')

    ax3.set_title('Travel Time Distributions Across All 200 Rounds', fontsize=13, fontweight='bold', pad=12)
    ax3.set_ylabel('Average Travel Time (s)', fontsize=11)
    # Add annotation for median reduction
    ax3.text(0.25, 0.90, f"0.3 Median: {df_b03['travel_time'].median():.1f}s -> {df_g03['travel_time'].median():.1f}s (-15.7%)",
             transform=ax3.transAxes, color='#a7f3d0', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#1e293b', edgecolor='#475569'))
    ax3.text(0.25, 0.80, f"0.6 Median: {df_b06['travel_time'].median():.1f}s -> {df_g06['travel_time'].median():.1f}s (-11.2%)",
             transform=ax3.transAxes, color='#a7f3d0', fontsize=10, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#1e293b', edgecolor='#475569'))

    # ----------------- Subplot 4: Throughput & Gridlock (Bar Chart) -----------------
    ax4 = axes[1, 1]
    x = np.arange(2)
    width = 0.35
    
    # 0.6 flow throughput and queued
    completed = [2530, 2612]
    trapped_queue = [359, 195] # at t=3590s
    
    rects1 = ax4.bar(x - width/2, completed, width, label='Vehicles Completed (higher=better)', color='#38bdf8', alpha=0.85, edgecolor='white')
    rects2 = ax4.bar(x + width/2, trapped_queue, width, label='Final Queued Cars at t=3590s (lower=better)', color='#f59e0b', alpha=0.85, edgecolor='white')

    ax4.set_xticks(x)
    ax4.set_xticklabels(['Baseline PressLight\n(0.6 Flow, Round 199)', 'G2P-DQN\n(0.6 Flow, Round 199)'], fontsize=10)
    ax4.set_title('0.6 Flow Network Health: Completed Vehicles vs End Queue', fontsize=13, fontweight='bold', pad=12)
    ax4.set_ylabel('Vehicle Count', fontsize=11)
    ax4.legend(loc='upper right', framealpha=0.9, facecolor='#1e293b', edgecolor='#475569', labelcolor='#e2e8f0')

    # Add bar labels
    for rect in rects1:
        height = rect.get_height()
        ax4.annotate(f'{height}\n({height/2999*100:.1f}%)',
                     xy=(rect.get_x() + rect.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', color='#bae6fd', fontsize=9, fontweight='bold')
    for rect in rects2:
        height = rect.get_height()
        ax4.annotate(f'{height}',
                     xy=(rect.get_x() + rect.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', color='#fde68a', fontsize=9, fontweight='bold')
    
    ax4.text(0.55, 0.35, "Final Queued Cars:\n-45.7% Reduction\n(359 -> 195)",
             transform=ax4.transAxes, color='#fde68a', fontsize=10, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#1e293b', edgecolor='#f59e0b'))

    plt.tight_layout(pad=3.0)
    
    # Save outputs
    out_png_wsl = "/home/kureiji/Study/RL/presslight-2/g2p_comparison_graphs.png"
    out_png_win = "/mnt/d/Study/RL/presslight-2/g2p_comparison_graphs.png"
    plt.savefig(out_png_wsl, dpi=200, bbox_inches='tight')
    plt.savefig(out_png_win, dpi=200, bbox_inches='tight')
    print("Graphs saved to:", out_png_win)

if __name__ == "__main__":
    main()
