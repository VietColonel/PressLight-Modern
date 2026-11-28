import os
import glob
import json
import pickle
import pandas as pd
import numpy as np

def extract_run_metrics(run_dir, total_defined=2999):
    test_round_dir = os.path.join(run_dir, "test_round")
    if not os.path.exists(test_round_dir):
        print(f"Directory not found: {test_round_dir}")
        return None

    # Load metrics_log.csv for official logged ATT if available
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
                # Fast CSV read
                with open(c, "r") as f:
                    lines = f.readlines()
                for line in lines[1:]: # skip header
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
            except Exception as e:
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

        # Use logged ATT if present, otherwise mean duration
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

def find_latest_run(base, memo, traffic_keyword):
    pattern = os.path.join(base, "records", memo, f"*{traffic_keyword}*")
    matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None

def main():
    base = os.path.abspath(os.path.dirname(__file__))
    
    # Auto-discover latest runs or fall back to default
    b03 = find_latest_run(base, "test", "0.3_synthetic")
    g03 = find_latest_run(base, "test_g2p", "0.3_synthetic")
    b06 = find_latest_run(base, "test", "0.6_synthetic")
    g06 = find_latest_run(base, "test_g2p", "0.6_synthetic")
    
    runs = {}
    if b03: runs["b03"] = b03
    if g03: runs["g03"] = g03
    if b06: runs["b06"] = b06
    if g06: runs["g06"] = g06

    print("Discovered runs to process:", {k: os.path.basename(v) for k, v in runs.items()})

    for k, path in runs.items():
        df = extract_run_metrics(path)
        if df is not None:
            out_csv = os.path.join(base, f"metrics_triplet_{k}.csv")
            df.to_csv(out_csv, index=False)
            print(f"Saved {out_csv}")

if __name__ == "__main__":
    main()
