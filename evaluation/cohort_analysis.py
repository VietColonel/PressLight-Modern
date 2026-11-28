import os
import glob
import json
import pandas as pd

def check_cohort(run_path, flow_path, max_spawn_time=3000):
    if not os.path.exists(flow_path):
        print(f"Flow path not found: {flow_path}")
        return
    with open(flow_path) as f:
        flows = json.load(f)
        
    cohort_ids = set()
    for idx, f in enumerate(flows):
        if f["startTime"] <= max_spawn_time:
            cohort_ids.add(f"flow_{idx}_0")
            
    round_dir = os.path.join(run_path, "test_round", "round_199")
    if not os.path.exists(round_dir):
        print(f"Round dir not found: {round_dir}")
        return
        
    csvs = glob.glob(os.path.join(round_dir, "vehicle_inter_*.csv"))
    completed_cohort = set()
    for c in csvs:
        df = pd.read_csv(c, header=None)
        valid = df.dropna(subset=[2])
        completed_cohort.update(set(valid[0].unique()).intersection(cohort_ids))
        
    tot = len(cohort_ids)
    cleared = len(completed_cohort)
    trapped = tot - cleared
    pct_trapped = (trapped / tot) * 100.0 if tot > 0 else 0
    pct_cleared = (cleared / tot) * 100.0 if tot > 0 else 0
    
    cooldown = 3600 - max_spawn_time
    print(f"\nCohort Analysis: Spawned <= {max_spawn_time}s (Given >= {cooldown}s buffer to finish):")
    print(f"  Run: {os.path.basename(run_path)}")
    print(f"  Total Cohort Vehicles : {tot}")
    print(f"  Successfully Cleared  : {cleared} ({pct_cleared:.1f}%)")
    print(f"  Genuinely TRAPPED     : {trapped} ({pct_trapped:.1f}%)")

if __name__ == "__main__":
    runs = [
        (r"/home/kureiji/Study/RL/presslight-2/records/test/anon_1_4_200_0.3_synthetic.json_10_16_21_37_32",
         r"/home/kureiji/Study/RL/presslight-2/data/template_lsr/1_4/anon_1_4_200_0.3_synthetic.json", "1x4 Symmetric (Vol 200)"),
        (r"/home/kureiji/Study/RL/presslight-2/records/test/anon_1_4_asym_300_0.3_synthetic.json_10_18_11_51_24",
         r"/home/kureiji/Study/RL/presslight-2/data/template_lsr/1_4_asym/anon_1_4_asym_300_0.3_synthetic.json", "1x4 Asymmetric (Vol 300)"),
        (r"/home/kureiji/Study/RL/presslight-2/records/test/anon_2_2_asym_300_0.3_synthetic.json_10_19_01_49_43",
         r"/home/kureiji/Study/RL/presslight-2/data/template_lsr/2_2_asym/anon_2_2_asym_300_0.3_synthetic.json", "2x2 Asymmetric (Vol 300)"),
        (r"/home/kureiji/Study/RL/presslight-2/records/test/anon_1_4_700_0.3_synthetic.json_10_17_18_55_27",
         r"/home/kureiji/Study/RL/presslight-2/data/template_lsr/1_4/anon_1_4_700_0.3_synthetic.json", "1x4 Heavy Flood (Vol 700)"),
    ]
    for r_path, f_path, label in runs:
        print(f"\n==================== {label} ====================")
        check_cohort(r_path, f_path, max_spawn_time=3000)
