import os
import glob
import pandas as pd
import numpy as np

def analyze_curve(csv_path, label):
    if not os.path.exists(csv_path):
        print(f"[{label}] File not found: {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    if "round" not in df.columns or "travel_time" not in df.columns:
        print(f"[{label}] Unexpected columns in {csv_path}: {df.columns.tolist()}")
        return None
    
    total_rounds = len(df)
    initial_att = df["travel_time"].iloc[0]
    best_att = df["travel_time"].min()
    best_round = df["travel_time"].idxmin()
    final_att = df["travel_time"].iloc[-1]
    
    # Distribution stats
    under_100 = (df["travel_time"] < 100).sum()
    under_80 = (df["travel_time"] < 80).sum()
    median_att = df["travel_time"].median()
    p25 = df["travel_time"].quantile(0.25)
    p75 = df["travel_time"].quantile(0.75)
    
    # Last 20 rounds mean & std
    tail_window = min(20, total_rounds)
    final_window_mean = df["travel_time"].iloc[-tail_window:].mean()
    final_window_std = df["travel_time"].iloc[-tail_window:].std()
    
    print(f"\n{'='*60}")
    print(f"  Learning Curve Summary: {label}")
    print(f"{'='*60}")
    print(f"  Total Rounds Recorded : {total_rounds}")
    print(f"  Round 0 (Initial ATT) : {initial_att:.2f}s")
    print(f"  Best ATT Achieved     : {best_att:.2f}s (at round {best_round})")
    print(f"  Median ATT            : {median_att:.2f}s (IQR: {p25:.2f}s - {p75:.2f}s)")
    print(f"  Rounds with ATT < 100s: {under_100}/{total_rounds} ({under_100/total_rounds*100:.1f}%)")
    print(f"  Rounds with ATT < 80s : {under_80}/{total_rounds} ({under_80/total_rounds*100:.1f}%)")
    print(f"  Final Round ATT       : {final_att:.2f}s")
    print(f"  Final {tail_window}-Round Mean ATT  : {final_window_mean:.2f}s (± {final_window_std:.2f}s)")
    return {
        "label": label,
        "rounds": total_rounds,
        "initial": initial_att,
        "best": best_att,
        "best_round": best_round,
        "median": median_att,
        "under_100": under_100,
        "final": final_att,
        "final_mean": final_window_mean,
        "final_std": final_window_std
    }

def main():
    base_dir = os.path.abspath(os.path.dirname(__file__))
    
    # 1_4_asym 0.3 synthetic
    b03_runs = sorted(glob.glob(os.path.join(base_dir, "records/test/anon_1_4_asym_300_0.3_synthetic*")))
    baseline_1_4_03 = os.path.join(b03_runs[-1], "metrics_log.csv") if b03_runs else None
    
    # Find latest g2p run for 1_4_asym 0.3
    g2p_03_runs = sorted(glob.glob(os.path.join(base_dir, "records/test_g2p/anon_1_4_asym_300_0.3_synthetic*")))
    latest_g2p_03 = os.path.join(g2p_03_runs[-1], "metrics_log.csv") if g2p_03_runs else None
    
    # Find latest g2p run for 1_4_asym 0.6
    g2p_06_runs = sorted(glob.glob(os.path.join(base_dir, "records/test_g2p/anon_1_4_asym_300_0.6_synthetic*")))
    latest_g2p_06 = os.path.join(g2p_06_runs[-1], "metrics_log.csv") if g2p_06_runs else None
    
    # Baseline 1_4_asym 0.6
    b06_runs = sorted(glob.glob(os.path.join(base_dir, "records/test/anon_1_4_asym_300_0.6_synthetic*")))
    baseline_1_4_06 = os.path.join(b06_runs[-1], "metrics_log.csv") if b06_runs else None

    print("\n" + "#"*60)
    print("      BENCHMARK 1_4_asym (Volume 300, 0.3 Synthetic Flow)")
    print("#"*60)
    b03 = analyze_curve(baseline_1_4_03, "Baseline PressLight (0.3)")
    g03 = analyze_curve(latest_g2p_03, "G2P-DQN (0.3)")
    
    if b03 and g03:
        diff_best = (g03['best'] - b03['best']) / b03['best'] * 100
        diff_mean = (g03['final_mean'] - b03['final_mean']) / b03['final_mean'] * 100
        print("\n--> Direct Comparison (0.3):")
        print(f"    Best ATT:  {b03['best']:.2f}s (Baseline) vs {g03['best']:.2f}s (G2P-DQN) [{diff_best:+.1f}%]")
        print(f"    Tail Mean: {b03['final_mean']:.2f}s (Baseline) vs {g03['final_mean']:.2f}s (G2P-DQN) [{diff_mean:+.1f}%]")

    print("\n" + "#"*60)
    print("      BENCHMARK 1_4_asym (Volume 300, 0.6 Synthetic Flow)")
    print("#"*60)
    b06 = analyze_curve(baseline_1_4_06, "Baseline PressLight (0.6)")
    g06 = analyze_curve(latest_g2p_06, "G2P-DQN (0.6)")
    
    if b06 and g06:
        diff_best = (g06['best'] - b06['best']) / b06['best'] * 100
        diff_mean = (g06['final_mean'] - b06['final_mean']) / b06['final_mean'] * 100
        print("\n--> Direct Comparison (0.6):")
        print(f"    Best ATT:  {b06['best']:.2f}s (Baseline) vs {g06['best']:.2f}s (G2P-DQN) [{diff_best:+.1f}%]")
        print(f"    Tail Mean: {b06['final_mean']:.2f}s (Baseline) vs {g06['final_mean']:.2f}s (G2P-DQN) [{diff_mean:+.1f}%]")

if __name__ == "__main__":
    main()
