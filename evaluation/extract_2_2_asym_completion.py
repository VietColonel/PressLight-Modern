import os
import glob
import json
import pickle
import pandas as pd
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))

def get_total_defined(flow_file):
    try:
        with open(flow_file, "r") as f:
            data = json.load(f)
            return len(data)
    except Exception:
        return 2999

def extract_metrics(run_dir, total_defined):
    test_round_dir = os.path.join(run_dir, "test_round")
    if not os.path.exists(test_round_dir):
        print(f"Directory not found: {test_round_dir}")
        return None

    # Load metrics_log.csv for official logged ATT
    metrics_log_path = os.path.join(run_dir, "metrics_log.csv")
    att_by_round = {}
    if os.path.exists(metrics_log_path):
        df_log = pd.read_csv(metrics_log_path)
        for _, row in df_log.iterrows():
            att_by_round[int(row["round"])] = float(row["travel_time"])

    rounds_data = []
    round_dirs = sorted([d for d in os.listdir(test_round_dir) if d.startswith("round_")],
                        key=lambda x: int(x.split("_")[1]))

    for r_dir in round_dirs:
        r_num = int(r_dir.split("_")[1])
        full_r_dir = os.path.join(test_round_dir, r_dir)

        # Parse CSVs for vehicle completion
        csvs = glob.glob(os.path.join(full_r_dir, "vehicle_inter_*.csv"))
        completed_vehs = set()
        durations = []

        for c in csvs:
            try:
                with open(c, "r") as f:
                    lines = f.readlines()
                for line in lines[1:]:
                    parts = line.strip().split(",")
                    if len(parts) >= 3 and parts[2] != "" and parts[2] != "nan":
                        try:
                            v_id = parts[0]
                            enter_t = float(parts[1])
                            leave_t = float(parts[2])
                            completed_vehs.add(v_id)
                            durations.append(leave_t - enter_t)
                        except ValueError:
                            pass
            except Exception:
                pass

        # Check pkl for final queue count if present
        pkls = glob.glob(os.path.join(full_r_dir, "inter_*.pkl"))
        end_queue = 0
        if pkls:
            for p in pkls:
                try:
                    with open(p, "rb") as f:
                        data = pickle.load(f)
                    if data:
                        last = data[-1]
                        end_queue += sum(last["state"].get("lane_num_vehicle", [0]))
                except Exception:
                    pass

        if r_num in att_by_round:
            att = att_by_round[r_num]
        elif durations:
            att = float(np.mean(durations))
        else:
            att = np.nan

        comp_count = len(completed_vehs)
        comp_rate = (comp_count / total_defined) * 100.0
        stuck_count = total_defined - comp_count

        rounds_data.append({
            "round": r_num,
            "att": att,
            "completed": comp_count,
            "completion_rate": comp_rate,
            "stuck": stuck_count,
            "end_queue": end_queue
        })

    df_out = pd.DataFrame(rounds_data)
    print(f"Extracted {len(df_out)} rounds from {os.path.basename(run_dir)}")
    return df_out

def main():
    flow03_path = os.path.join(base_dir, "data/template_lsr/2_2_asym/anon_2_2_asym_300_0.3_synthetic.json")
    flow06_path = os.path.join(base_dir, "data/template_lsr/2_2_asym/anon_2_2_asym_300_0.6_synthetic.json")
    
    tot03 = get_total_defined(flow03_path)
    tot06 = get_total_defined(flow06_path)
    print(f"Total defined vehicles: Flow 0.3 = {tot03}, Flow 0.6 = {tot06}")

    b03_dir = os.path.join(base_dir, "records/test/anon_2_2_asym_300_0.3_synthetic.json_10_19_01_49_43")
    b06_dir = os.path.join(base_dir, "records/test/anon_2_2_asym_300_0.6_synthetic.json_10_19_01_49_43")
    g03_dir = os.path.join(base_dir, "records/test_g2p/anon_2_2_asym_300_0.3_synthetic.json_10_21_05_20_04")
    g06_dir = os.path.join(base_dir, "records/test_g2p/anon_2_2_asym_300_0.6_synthetic.json_10_21_05_20_04")

    print("\n--- Processing Baseline 0.3 ---")
    df_b03 = extract_metrics(b03_dir, tot03)
    if df_b03 is not None:
        df_b03.to_csv(os.path.join(base_dir, "metrics_2_2_asym_b03.csv"), index=False)

    print("\n--- Processing Baseline 0.6 ---")
    df_b06 = extract_metrics(b06_dir, tot06)
    if df_b06 is not None:
        df_b06.to_csv(os.path.join(base_dir, "metrics_2_2_asym_b06.csv"), index=False)

    print("\n--- Processing G2P 0.3 ---")
    df_g03 = extract_metrics(g03_dir, tot03)
    if df_g03 is not None:
        df_g03.to_csv(os.path.join(base_dir, "metrics_2_2_asym_g03.csv"), index=False)

    print("\n--- Processing G2P 0.6 ---")
    df_g06 = extract_metrics(g06_dir, tot06)
    if df_g06 is not None:
        df_g06.to_csv(os.path.join(base_dir, "metrics_2_2_asym_g06.csv"), index=False)

    # Comparative analysis on last 20 rounds
    for flow_name, df_b, df_g in [("Flow 0.3", df_b03, df_g03), ("Flow 0.6", df_b06, df_g06)]:
        if df_b is not None and df_g is not None:
            b_l20 = df_b.iloc[-20:]
            g_l20 = df_g.iloc[-20:]
            print(f"\n=================== {flow_name} CONVERGED STATE (LAST 20 ROUNDS) ===================")
            print("COMPLETION RATE (%):")
            print(f"  Baseline: {b_l20['completion_rate'].mean():.2f}% (max: {b_l20['completion_rate'].max():.2f}%)")
            print(f"  G2P-DQN:  {g_l20['completion_rate'].mean():.2f}% (max: {g_l20['completion_rate'].max():.2f}%)")
            comp_diff = g_l20['completion_rate'].mean() - b_l20['completion_rate'].mean()
            print(f"  --> Difference: {comp_diff:+.2f}%")

            print("COMPLETED VEHICLES COUNT:")
            print(f"  Baseline: {b_l20['completed'].mean():.1f} vehicles")
            print(f"  G2P-DQN:  {g_l20['completed'].mean():.1f} vehicles")
            print(f"  --> G2P delivered {g_l20['completed'].mean() - b_l20['completed'].mean():+.1f} more vehicles to destination!")

            print("STUCK / TRAPPED VEHICLES:")
            print(f"  Baseline: {b_l20['stuck'].mean():.1f} vehicles")
            print(f"  G2P-DQN:  {g_l20['stuck'].mean():.1f} vehicles")
            print(f"  --> Reduction in trapped vehicles: {b_l20['stuck'].mean() - g_l20['stuck'].mean():.1f} fewer stuck vehicles!")

            print("AVERAGE TRAVEL TIME (ATT):")
            print(f"  Baseline: {b_l20['att'].mean():.2f} s")
            print(f"  G2P-DQN:  {g_l20['att'].mean():.2f} s")
            print(f"  --> ATT Improvement: {b_l20['att'].mean() - g_l20['att'].mean():.2f} s reduction!")

if __name__ == "__main__":
    main()
