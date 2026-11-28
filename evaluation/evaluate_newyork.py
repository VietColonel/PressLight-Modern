import os
import glob
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AVENUE_MAPPING = {
    "anon_16_1_300_newyork_real_1": {"name": "8th Avenue (real_1)", "vehicles": 6831},
    "anon_16_1_300_newyork_real_2": {"name": "9th Avenue (real_2)", "vehicles": 4090},
    "anon_16_1_300_newyork_real_3": {"name": "10th Avenue (real_3)", "vehicles": 6134},
    "anon_16_1_300_newyork_real_4": {"name": "11th Avenue (real_4)", "vehicles": 4567},
}

def get_total_defined_vehicles(traffic_file, data_dir="data/template_lsr/NewYork"):
    # Try exact lookup from map
    for k, v in AVENUE_MAPPING.items():
        if k in traffic_file:
            return v["vehicles"]
    
    # Try reading json directly if available
    json_path = os.path.join(data_dir, traffic_file if traffic_file.endswith(".json") else traffic_file + ".json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
                return len(data)
        except Exception:
            pass
    return 5000  # fallback default

def extract_run_metrics(run_dir):
    test_round_dir = os.path.join(run_dir, "test_round")
    if not os.path.exists(test_round_dir):
        return None

    run_basename = os.path.basename(run_dir)
    total_defined = get_total_defined_vehicles(run_basename)

    # 1. Parse metrics_log.csv if present
    metrics_log_path = os.path.join(run_dir, "metrics_log.csv")
    att_by_round = {}
    if os.path.exists(metrics_log_path):
        try:
            df_log = pd.read_csv(metrics_log_path)
            for _, row in df_log.iterrows():
                att_by_round[int(row["round"])] = float(row["travel_time"])
        except Exception as e:
            print(f"Warning reading metrics_log.csv: {e}")

    # 2. Iterate round folders
    round_dirs = sorted([d for d in os.listdir(test_round_dir) if d.startswith("round_")],
                        key=lambda x: int(x.split("_")[1]))

    rounds_data = []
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

        # Parse pkls for queue length
        pkls = glob.glob(os.path.join(full_r_dir, "inter_*.pkl"))
        end_queue = 0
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
        comp_rate = (comp_count / total_defined) * 100.0 if total_defined > 0 else 0.0
        stuck_count = max(0, total_defined - comp_count)

        rounds_data.append({
            "round": r_num,
            "att": round(att, 2) if not np.isnan(att) else np.nan,
            "completed": comp_count,
            "completion_rate": round(comp_rate, 2),
            "stuck": stuck_count,
            "end_queue": end_queue
        })

    if not rounds_data:
        return None

    df = pd.DataFrame(rounds_data)
    return df

def find_latest_newyork_runs(records_root="records"):
    found_runs = {}
    for memo in ["test", "test_g2p"]:
        memo_dir = os.path.join(records_root, memo)
        if not os.path.exists(memo_dir):
            continue
        for sub in sorted(os.listdir(memo_dir)):
            if "newyork" in sub:
                full_path = os.path.join(memo_dir, sub)
                for key in AVENUE_MAPPING.keys():
                    if key in sub:
                        tag = f"{key}_{memo}"
                        found_runs[tag] = full_path
    return found_runs

def plot_metrics(df, title, out_png):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # ATT
    axes[0].plot(df["round"], df["att"], marker='o', markersize=3, color='#1f77b4', linewidth=1.8)
    axes[0].set_title("Average Travel Time (s)")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(True, linestyle='--', alpha=0.6)

    # Completion Rate
    axes[1].plot(df["round"], df["completion_rate"], marker='s', markersize=3, color='#2ca02c', linewidth=1.8)
    axes[1].set_title("Completion Rate (%)")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Percent (%)")
    axes[1].grid(True, linestyle='--', alpha=0.6)

    # End Queue / Stuck
    axes[2].plot(df["round"], df["end_queue"], marker='^', markersize=3, color='#d62728', linewidth=1.8)
    axes[2].set_title("End Queue Count")
    axes[2].set_xlabel("Round")
    axes[2].set_ylabel("Vehicles")
    axes[2].grid(True, linestyle='--', alpha=0.6)

    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"📊 Saved plot: {out_png}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract & plot metrics for New York PressLight runs")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_records = os.path.join(script_dir, "records")
    parser.add_argument("--records", type=str, default=default_records, help="Root records path")
    parser.add_argument("--out", type=str, default=script_dir, help="Output directory")
    args = parser.parse_args()

    runs = find_latest_newyork_runs(args.records)
    if not runs:
        print("No New York run directories found in:", args.records)
        return

    print(f"Found {len(runs)} New York runs to evaluate:")
    for tag, r_path in runs.items():
        print(f" - [{tag}]: {r_path}")
        df = extract_run_metrics(r_path)
        if df is not None and len(df) > 0:
            csv_path = os.path.join(args.out, f"metrics_{tag}.csv")
            df.to_csv(csv_path, index=False)
            print(f"   -> Extracted {len(df)} rounds. Saved {csv_path}")

            # Best & Final metrics
            best_att = df["att"].min()
            final_att = df["att"].iloc[-1]
            final_comp = df["completion_rate"].iloc[-1]
            print(f"   -> Final ATT: {final_att:.2f}s | Best ATT: {best_att:.2f}s | Completion Rate: {final_comp:.1f}%")

            # Plot
            plot_png = os.path.join(args.out, f"plot_{tag}.png")
            plot_metrics(df, f"New York Evaluation: {tag}", plot_png)

if __name__ == "__main__":
    main()
