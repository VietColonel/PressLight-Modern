import os
import pandas as pd
import numpy as np
from math import isnan

base_dir = r"d:\Study\RL\presslight-2\records\test\anon_1_6_300_0.3_synthetic.json_09_28_00_40_21"
test_dir = os.path.join(base_dir, "test_round")
metrics_file = os.path.join(base_dir, "metrics_log.csv")

# Intersection names from roadnet
inter_names = ["1_1", "2_1", "3_1", "4_1", "5_1", "6_1"]

with open(metrics_file, "w") as f_metric:
    f_metric.write("round,travel_time\n")

    for cnt_round in range(300):
        record_dir = os.path.join(test_dir, f"round_{cnt_round}")
        if not os.path.exists(record_dir):
            continue
            
        ave_duration_all = []
        for inter_id in inter_names:
            csv_path = os.path.join(record_dir, f"vehicle_inter_{inter_id}.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path, sep=',', header=0, dtype={0: str, 1: float, 2: float},
                                 names=["vehicle_id", "enter_time", "leave_time"])
                duration = df["leave_time"].values - df["enter_time"].values
                ave_duration = np.mean([t for t in duration if not isnan(t)])
                ave_duration_all.append(ave_duration)
        
        if ave_duration_all:
            final_duration = np.mean(ave_duration_all)
            f_metric.write(f"{cnt_round},{final_duration}\n")
            print(f"Round {cnt_round} Average Travel Time: {final_duration:.2f}s")
        else:
            print(f"No data for round {cnt_round}")
            
print(f"\nSuccess! Metrics saved to: {metrics_file}")
