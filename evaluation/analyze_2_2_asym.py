import os
import glob
import pandas as pd
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))

print("=== 2_2_asym Local Run Analysis ===")

# Paths for Baseline and G2P
b03_dir = os.path.join(base_dir, "records/test/anon_2_2_asym_300_0.3_synthetic.json_10_19_01_49_43")
b06_dir = os.path.join(base_dir, "records/test/anon_2_2_asym_300_0.6_synthetic.json_10_19_01_49_43")

g03_dir = os.path.join(base_dir, "records/test_g2p/anon_2_2_asym_300_0.3_synthetic.json_10_21_05_20_04")
g06_dir = os.path.join(base_dir, "records/test_g2p/anon_2_2_asym_300_0.6_synthetic.json_10_21_05_20_04")

for name, path_b, path_g in [("Flow 0.3", b03_dir, g03_dir), ("Flow 0.6", b06_dir, g06_dir)]:
    print(f"\n--- {name} ---")
    log_b = os.path.join(path_b, "metrics_log.csv")
    log_g = os.path.join(path_g, "metrics_log.csv")
    
    if os.path.exists(log_b) and os.path.exists(log_g):
        df_b = pd.read_csv(log_b)
        df_g = pd.read_csv(log_g)
        
        print(f"Total Rounds: Baseline={len(df_b)}, G2P={len(df_g)}")
        
        b_att = df_b['travel_time']
        g_att = df_g['travel_time']
        
        print(f"Baseline ATT: Overall Mean={b_att.mean():.2f}s | Min={b_att.min():.2f}s | Last 20 Mean={b_att.iloc[-20:].mean():.2f}s")
        print(f"G2P-DQN  ATT: Overall Mean={g_att.mean():.2f}s | Min={g_att.min():.2f}s | Last 20 Mean={g_att.iloc[-20:].mean():.2f}s")
        
        diff = b_att.iloc[-20:].mean() - g_att.iloc[-20:].mean()
        pct = (diff / b_att.iloc[-20:].mean()) * 100.0
        if diff > 0:
            print(f"--> G2P-DQN reduces travel time by {diff:.2f}s ({pct:.1f}% improvement) in converged state!")
        else:
            print(f"--> Difference: {diff:.2f}s ({pct:.1f}%)")
    else:
        print(f"Missing logs: log_b exists={os.path.exists(log_b)}, log_g exists={os.path.exists(log_g)}")

# Check timing of G2P run
if os.path.exists(g03_dir):
    test_rounds = [d for d in os.listdir(os.path.join(g03_dir, "test_round")) if d.startswith("round_")]
    print(f"\nTotal test round directories in G2P 0.3: {len(test_rounds)}")
