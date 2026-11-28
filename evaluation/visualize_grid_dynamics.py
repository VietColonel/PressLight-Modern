import os
import sys
import glob
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def find_latest_run(base_dirs):
    for base in base_dirs:
        if os.path.exists(base):
            runs = [os.path.join(base, d) for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
            if runs:
                runs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                return runs[0]
    return None

def parse_round_data(round_dir):
    """
    Parses all inter_{i}.pkl and vehicle_inter_{x}_{y}.csv in a round folder.
    """
    inter_pkls = sorted(glob.glob(os.path.join(round_dir, "inter_*.pkl")))
    csv_files = sorted(glob.glob(os.path.join(round_dir, "vehicle_inter_*.csv")))
    
    num_inter = len(inter_pkls)
    if num_inter == 0:
        return None
        
    inter_data = []
    for pkl_path in inter_pkls:
        try:
            with open(pkl_path, "rb") as f:
                inter_data.append(pickle.load(f))
        except Exception as e:
            print(f"Warning: Failed to load {pkl_path}: {e}")
            return None
            
    # Process time-series
    time_steps = [step["time"] for step in inter_data[0]]
    time_min = np.array(time_steps) / 60.0  # in minutes
    
    metrics = {
        "num_inter": num_inter,
        "time_min": time_min,
        "intersections": []
    }
    
    total_corridor_waiting = np.zeros(len(time_steps))
    total_cross_waiting = np.zeros(len(time_steps))
    total_corridor_vehicles = np.zeros(len(time_steps))
    total_cross_vehicles = np.zeros(len(time_steps))
    
    for i, data in enumerate(inter_data):
        # Pressure: first 12 elements are entering lanes (0-5 EW corridor, 6-11 NS cross street)
        ew_waiting = np.array([sum(max(0, p) for p in step["state"]["pressure"][0:6]) for step in data])
        ns_waiting = np.array([sum(max(0, p) for p in step["state"]["pressure"][6:12]) for step in data])
        tot_waiting = ew_waiting + ns_waiting
        
        # Vehicle counts
        ew_veh = np.array([sum(step["state"]["lane_num_vehicle"][0:6]) for step in data])
        ns_veh = np.array([sum(step["state"]["lane_num_vehicle"][6:12]) for step in data])
        
        # Phase distribution
        phases = [step["state"]["cur_phase"][0] for step in data]
        phase_ew = sum(1 for p in phases if p in [1, 2]) / len(phases) * 100.0  # East-West phases
        phase_ns = sum(1 for p in phases if p in [3, 4]) / len(phases) * 100.0  # North-South phases
        
        total_corridor_waiting += ew_waiting
        total_cross_waiting += ns_waiting
        total_corridor_vehicles += ew_veh
        total_cross_vehicles += ns_veh
        
        metrics["intersections"].append({
            "id": i,
            "total_waiting": tot_waiting,
            "ew_waiting": ew_waiting,
            "ns_waiting": ns_waiting,
            "ew_vehicles": ew_veh,
            "ns_vehicles": ns_veh,
            "phase_ew": phase_ew,
            "phase_ns": phase_ns,
            "phases": phases
        })
        
    metrics["total_corridor_waiting"] = total_corridor_waiting
    metrics["total_cross_waiting"] = total_cross_waiting
    metrics["total_corridor_vehicles"] = total_corridor_vehicles
    metrics["total_cross_vehicles"] = total_cross_vehicles
    
    # Process vehicle CSVs for travel time and throughput
    csv_stats = []
    for csv_path in csv_files:
        inter_name = os.path.basename(csv_path).replace("vehicle_inter_", "").replace(".csv", "")
        try:
            df = pd.read_csv(csv_path, header=None, names=["veh_id", "enter_time", "leave_time"])
            valid = df.dropna(subset=["enter_time", "leave_time"])
            durations = valid["leave_time"] - valid["enter_time"]
            avg_duration = durations.mean() if len(durations) > 0 else 0.0
            throughput = len(valid)
            csv_stats.append({
                "inter_name": inter_name,
                "avg_travel_time": avg_duration,
                "throughput": throughput
            })
        except Exception as e:
            print(f"Warning: Failed reading {csv_path}: {e}")
            
    metrics["csv_stats"] = csv_stats
    return metrics

def plot_dashboard(run_dir, round_num=None, output_path=None):
    test_round_dir = os.path.join(run_dir, "test_round")
    if not os.path.exists(test_round_dir):
        print(f"Error: {test_round_dir} not found.")
        return
        
    all_rounds = [d for d in os.listdir(test_round_dir) if d.startswith("round_")]
    if not all_rounds:
        print("No round directories found.")
        return
        
    round_nums = sorted([int(r.split("_")[1]) for r in all_rounds])
    target_round = round_nums[-1] if (round_num is None or round_num < 0) else round_num
    
    round_folder = os.path.join(test_round_dir, f"round_{target_round}")
    print(f"Analyzing Round {target_round} from: {round_folder}")
    
    metrics = parse_round_data(round_folder)
    if metrics is None:
        print("Failed to parse metrics.")
        return
        
    run_name = os.path.basename(os.path.normpath(run_dir))
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    fig.suptitle(f"Grid Dynamics & Intersection Diagnostics — Round {target_round}\n[{run_name}]", 
                 fontsize=14, fontweight='bold', y=0.98)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # -------------------------------------------------------------
    # Subplot 1: Intersection Pressure / Waiting Vehicles over Time
    # -------------------------------------------------------------
    ax1 = axes[0, 0]
    for inter in metrics["intersections"]:
        c = colors[inter["id"] % len(colors)]
        ax1.plot(metrics["time_min"], inter["total_waiting"], label=f"Intersection {inter['id']+1}", 
                 color=c, linewidth=1.8, alpha=0.9)
    ax1.set_title("1. Waiting Vehicles (Queue) per Intersection", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Simulation Time (Minutes)", fontsize=11)
    ax1.set_ylabel("Total Waiting Vehicles (veh)", fontsize=11)
    ax1.legend(loc='upper left', frameon=True, framealpha=0.9)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # -------------------------------------------------------------
    # Subplot 2: Corridor (EW) vs Cross-Street (NS) Queues
    # -------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(metrics["time_min"], metrics["total_corridor_waiting"], 
             label="Main Corridor (East-West)", color="#2b5c8f", linewidth=2.2)
    ax2.plot(metrics["time_min"], metrics["total_cross_waiting"], 
             label="Cross Streets (North-South)", color="#d95f02", linewidth=2.2, linestyle='--')
    ax2.fill_between(metrics["time_min"], 0, metrics["total_cross_waiting"], color="#d95f02", alpha=0.15)
    ax2.set_title("2. Arterial Corridor vs Cross-Street Congestion", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Simulation Time (Minutes)", fontsize=11)
    ax2.set_ylabel("Queued Vehicles across Network (veh)", fontsize=11)
    ax2.legend(loc='upper left', frameon=True, framealpha=0.9)
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # -------------------------------------------------------------
    # Subplot 3: Per-Intersection Travel Time & Throughput
    # -------------------------------------------------------------
    ax3 = axes[1, 0]
    csv_stats = metrics.get("csv_stats", [])
    if csv_stats:
        inter_names = [f"Int {s['inter_name']}" for s in csv_stats]
        travel_times = [s["avg_travel_time"] for s in csv_stats]
        throughputs = [s["throughput"] for s in csv_stats]
        
        x = np.arange(len(inter_names))
        width = 0.4
        
        bars = ax3.bar(x - width/2, travel_times, width, label='Avg Delay/Travel Time (s)', color='#386cb0', alpha=0.85)
        ax3.set_ylabel("Travel Time (s)", fontsize=11, color='#386cb0')
        ax3.set_xticks(x)
        ax3.set_xticklabels(inter_names, fontsize=10)
        ax3.tick_params(axis='y', labelcolor='#386cb0')
        
        # Second axis for throughput
        ax3_twin = ax3.twinx()
        lines = ax3_twin.plot(x + width/2, throughputs, color='#e41a1c', marker='o', linewidth=2, label='Throughput (veh/hr)')
        ax3_twin.set_ylabel("Throughput (cleared vehicles)", fontsize=11, color='#e41a1c')
        ax3_twin.tick_params(axis='y', labelcolor='#e41a1c')
        ax3_twin.grid(False)
        
        # Add values on top of bars
        for bar in bars:
            height = bar.get_height()
            ax3.annotate(f"{height:.1f}s",
                         xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 3), textcoords="offset points",
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
                         
        ax3.set_title("3. Per-Intersection Delay & Throughput", fontsize=12, fontweight='bold')
    else:
        ax3.text(0.5, 0.5, "No vehicle CSV logs available", ha='center', va='center')
        ax3.set_title("3. Per-Intersection Delay & Throughput", fontsize=12, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.6)
    
    # -------------------------------------------------------------
    # Subplot 4: Signal Phase Split (EW vs NS Green Time %)
    # -------------------------------------------------------------
    ax4 = axes[1, 1]
    inter_ids = [f"Int {inter['id']+1}" for inter in metrics["intersections"]]
    ew_splits = [inter["phase_ew"] for inter in metrics["intersections"]]
    ns_splits = [inter["phase_ns"] for inter in metrics["intersections"]]
    
    x = np.arange(len(inter_ids))
    width = 0.5
    
    p1 = ax4.bar(x, ew_splits, width, label='East-West Green % (Avenue)', color='#4daf4a', alpha=0.85)
    p2 = ax4.bar(x, ns_splits, width, bottom=ew_splits, label='North-South Green % (Cross Street)', color='#984ea3', alpha=0.85)
    
    ax4.set_title("4. Signal Phase Allocation (% of 1-Hour Run)", fontsize=12, fontweight='bold')
    ax4.set_ylabel("Green Time Allocation (%)", fontsize=11)
    ax4.set_xticks(x)
    ax4.set_xticklabels(inter_ids, fontsize=10)
    ax4.set_ylim(0, 105)
    ax4.axhline(50, color='gray', linestyle=':', alpha=0.7)
    
    for i in range(len(inter_ids)):
        ax4.text(i, ew_splits[i]/2, f"{ew_splits[i]:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=9)
        ax4.text(i, ew_splits[i] + ns_splits[i]/2, f"{ns_splits[i]:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=9)
        
    ax4.legend(loc='lower right', frameon=True, framealpha=0.9)
    ax4.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if output_path is None:
        output_path = os.path.join(run_dir, f"grid_dynamics_round_{target_round}.png")
        
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Successfully generated grid dynamics plot: {output_path}")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize detailed grid and intersection dynamics.")
    parser.add_argument("--run_dir", type=str, default=None, help="Path to run record directory")
    parser.add_argument("--round", type=int, default=-1, help="Round number to analyze (-1 for latest)")
    parser.add_argument("--output", type=str, default=None, help="Output image file path")
    
    args = parser.parse_args()
    
    run_dir = args.run_dir
    if run_dir is None:
        candidate_dirs = [
            r"d:\Study\RL\presslight-2\records\test",
            "/home/kureiji/Study/RL/presslight-2/records/test"
        ]
        run_dir = find_latest_run(candidate_dirs)
        if run_dir is None:
            print("No test run directories found.")
            sys.exit(1)
            
    print(f"Using run directory: {run_dir}")
    plot_dashboard(run_dir, round_num=args.round, output_path=args.output)
