import os, glob, pickle
import pandas as pd
import numpy as np

def inspect_round(base_dir, round_num):
    round_dir = os.path.join(base_dir, "test_round", f"round_{round_num}")
    if not os.path.exists(round_dir):
        print(f"Round {round_num} directory not found.")
        return
        
    csvs = glob.glob(os.path.join(round_dir, "vehicle_inter_*.csv"))
    completed_durations = []
    total_records = 0
    nan_records = 0
    all_completed_vehs = set()
    all_seen_vehs = set()

    for c in csvs:
        df = pd.read_csv(c, header=0, names=["veh_id", "enter_time", "leave_time"])
        total_records += len(df)
        all_seen_vehs.update(df["veh_id"].unique())
        
        valid = df.dropna(subset=["leave_time"])
        nan_count = df["leave_time"].isna().sum()
        nan_records += nan_count
        
        all_completed_vehs.update(valid["veh_id"].unique())
        durations = valid["leave_time"] - valid["enter_time"]
        completed_durations.extend(durations.tolist())

    # Check pickle for queued cars
    pkls = sorted(glob.glob(os.path.join(round_dir, "inter_*.pkl")))
    trapped_end = 0
    total_on_lanes = 0
    actions_taken = []
    if pkls:
        for p in pkls:
            with open(p, "rb") as f:
                data = pickle.load(f)
            last = data[-1]
            total_on_lanes += sum(last["state"]["lane_num_vehicle"])
            for step in data:
                actions_taken.append(step["action"])

    print(f"--- Round {round_num} Breakdown ---")
    print(f"  Valid Completed Travel Times Count: {len(completed_durations)}")
    print(f"  Unique Completed Vehicles         : {len(all_completed_vehs)}")
    print(f"  Trapped / Unfinished Entries (NaN): {nan_records}")
    print(f"  Reported ATT (mean valid duration): {np.mean(completed_durations):.2f}s")
    print(f"  Median Valid Duration             : {np.median(completed_durations):.2f}s")
    print(f"  P90 Valid Duration                : {np.percentile(completed_durations, 90):.2f}s")
    print(f"  Total vehicles on lanes at end    : {total_on_lanes}")
    if actions_taken:
        action_series = pd.Series(actions_taken)
        print(f"  Action Distribution: {action_series.value_counts(normalize=True).to_dict()}")

def main():
    run_dir = "/home/kureiji/Study/RL/presslight-2/records/test_g2p/anon_1_4_asym_300_0.3_synthetic.json_10_20_04_03_41"
    for r in [0, 1, 5, 20, 50, 100, 150, 199]:
        inspect_round(run_dir, r)

if __name__ == "__main__":
    main()
