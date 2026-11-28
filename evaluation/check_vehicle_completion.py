import os
import glob
import json
import pandas as pd
import pickle

def check_run(path, total_defined):
    round_dir = os.path.join(path, "test_round", "round_199")
    if not os.path.exists(round_dir):
        print(f"Error: {round_dir} does not exist.")
        return
        
    csvs = glob.glob(os.path.join(round_dir, "vehicle_inter_*.csv"))
    all_completed_vehs = set()
    inter_veh_counts = {}
    
    for c in csvs:
        inter_name = os.path.basename(c).replace("vehicle_inter_", "").replace(".csv", "")
        df = pd.read_csv(c, header=None, names=["veh_id", "enter_time", "leave_time"])
        valid = df.dropna(subset=["leave_time"])
        all_completed_vehs.update(valid["veh_id"].unique())
        inter_veh_counts[inter_name] = len(valid)
        
    # Also check how many vehicles were still queued or on the road at the end
    pkl_files = sorted(glob.glob(os.path.join(round_dir, "inter_*.pkl")))
    still_trapped_waiting = 0
    total_vehicles_on_lanes = 0
    if pkl_files:
        for pkl in pkl_files:
            with open(pkl, "rb") as f:
                data = pickle.load(f)
            last_step = data[-1]
            still_trapped_waiting += sum(max(0, p) for p in last_step["state"]["pressure"][:12])
            total_vehicles_on_lanes += sum(last_step["state"]["lane_num_vehicle"])
            
    print(f"\n=======================================================")
    print(f"RUN: {os.path.basename(path)}")
    print(f"=======================================================")
    print(f"  Total vehicles defined in traffic flow : {total_defined}")
    print(f"  Vehicles that completed an intersection: {len(all_completed_vehs)}")
    print(f"  Vehicles trapped or never made it out : {total_defined - len(all_completed_vehs)} ({(total_defined - len(all_completed_vehs))/total_defined*100:.1f}%)")
    print(f"  Completion / Exit Rate                 : {len(all_completed_vehs)/total_defined*100:.1f}%")
    print(f"  Vehicles queued at final second (t=3590s): {still_trapped_waiting}")
    print(f"  Total vehicles on entering lanes at end  : {total_vehicles_on_lanes}")
    print(f"  Breakdown of vehicles cleared per intersection:")
    for k, v in sorted(inter_veh_counts.items()):
        print(f"    - Intersection {k}: {v} vehicles cleared")

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.dirname(__file__))
    
    # Auto-discover all test and test_g2p runs
    all_runs = sorted(glob.glob(os.path.join(base_dir, "records", "*", "*")))
    for r in all_runs:
        if os.path.isdir(r) and os.path.exists(os.path.join(r, "test_round")):
            total = 2399 if "2_2" in r else 2999
            check_run(r, total)
