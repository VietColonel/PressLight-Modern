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

def main():
    base = "/home/kureiji/Study/RL/presslight-2"
    runs = {
        "b03": os.path.join(base, "records/test/anon_1_4_asym_300_0.3_synthetic.json_10_18_11_51_24"),
        "g03": os.path.join(base, "records/test_g2p/anon_1_4_asym_300_0.3_synthetic.json_10_20_04_03_41"),
        "b06": os.path.join(base, "records/test/anon_1_4_asym_300_0.6_synthetic.json_10_18_11_51_24"),
        "g06": os.path.join(base, "records/test_g2p/anon_1_4_asym_300_0.6_synthetic.json_10_20_04_03_41"),
    }

    results = {}
    for k, path in runs.items():
        df = extract_run_metrics(path)
        if df is not None:
            results[k] = df
            out_csv = f"/mnt/d/Study/RL/presslight-2/metrics_triplet_{k}.csv"
            df.to_csv(out_csv, index=False)
            print(f"Saved {out_csv}")

if __name__ == "__main__":
    main()
