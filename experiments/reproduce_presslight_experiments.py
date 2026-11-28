"""
====================================================================================================
PRESSLIGHT EXPERIMENT REPLICATION SUITE (KDD 2019)
Paper: "PressLight: Learning Max Pressure for Traffic Signal Control"
Authors: Chacha Chen, Hua Wei, Nan Xu, Guanjie Zheng, Ming Yang, Yuanhao Xiong, Kai Xu, Zhenhui Li
====================================================================================================
This script defines and executes all experiment suites from the PressLight paper:
  - Suite 1: Main Synthetic Arterial Benchmark (1x6, 4 Traffic Regimes, Table 4)
  - Suite 2: Real-World NYC Manhattan Arterials (16x1, 8th/9th/10th/11th Avenues, Table 4)
  - Suite 3: Ablation Study on State & Reward Design (LIT vs LIT+out vs PressLight, Table 5)
  - Suite 4: Scalability Study (1x10, 1x20 Arterials and 3x3 Grid, Table 6)
  - Suite 5: GreenWave Offset Coordination Case Study (Section 6.6)
====================================================================================================
"""

import os
import sys
import argparse
import subprocess
import json
import pandas as pd

PAPER_BENCHMARKS = {
    "Table4_Synthetic_1_6": {
        "description": "Main 6-Intersection Arterial Benchmark under 4 Synthetic Traffic Regimes",
        "topology": "1_6",
        "runs": [
            {"name": "LightFlat", "file": "anon_1_6_300_0.3_synthetic.json", "vol": 300, "ratio": 0.3, "paper_att": 59.96},
            {"name": "LightPeak", "file": "anon_1_6_300_0.6_synthetic.json", "vol": 300, "ratio": 0.6, "paper_att": 61.34},
            {"name": "HeavyFlat", "file": "anon_1_6_700_0.3_synthetic.json", "vol": 700, "ratio": 0.3, "paper_att": 160.48},
            {"name": "HeavyPeak", "file": "anon_1_6_700_0.6_synthetic.json", "vol": 700, "ratio": 0.6, "paper_att": 184.51},
        ],
        "cmd_template": "python runexp.py --road_net 1_6 --volume {vol} --suffix {ratio} -syn --rounds {rounds}"
    },
    "Table4_RealWorld_NYC": {
        "description": "Real-World Manhattan Arterials (16 Intersections Each)",
        "topology": "16_1",
        "runs": [
            {"name": "8th_Ave_NYC", "file": "anon_16_1_300_newyork_real_1.json", "paper_att": 223.36},
            {"name": "9th_Ave_NYC", "file": "anon_16_1_300_newyork_real_2.json", "paper_att": 149.01},
            {"name": "10th_Ave_NYC", "file": "anon_16_1_300_newyork_real_3.json", "paper_att": 161.21},
            {"name": "11th_Ave_NYC", "file": "anon_16_1_300_newyork_real_4.json", "paper_att": 140.82},
        ],
        "cmd_template": "python runexp.py --road_net 16_1 -newyork --rounds {rounds}"
    },
    "Table5_Ablation": {
        "description": "Ablation on State Representation & Reward Design (HeavyFlat & HeavyPeak)",
        "topology": "1_6",
        "variants": [
            {"name": "LIT (Incoming queue only)", "mode": 0, "paper_hf": 233.17, "paper_hp": 258.33},
            {"name": "LIT+out (Incoming + Outgoing)", "mode": 1, "paper_hf": 201.56, "paper_hp": 281.21},
            {"name": "PressLight (Full Model)", "mode": 3, "paper_hf": 160.48, "paper_hp": 184.51},
        ],
        "cmd_template": "python runexp.py --road_net 1_6 --volume 700 --mode {mode} -syn --rounds {rounds}"
    },
    "Table6_Scalability": {
        "description": "Scalability to 10-Intersections, 20-Intersections, and 3x3 Grid Network",
        "topologies": [
            {"net": "1_10", "vol": 700, "paper_hf": 88.88, "paper_hp": 79.61},
            {"net": "1_20", "vol": 700, "paper_hf": 155.84, "paper_hp": 188.92},
            {"net": "3_3",  "vol": 700, "paper_hf": 251.02, "paper_hp": 262.46},
        ],
        "cmd_template": "python runexp.py --road_net {net} --volume 700 -syn --rounds {rounds}"
    },
    "Section6_GreenWave": {
        "description": "Uni-directional Uniform Flow Offset Coordination Case Study",
        "topology": "1_6",
        "runs": [
            {"name": "Light Uniform (300 vol)", "file": "anon_1_6_300_0.6_uni.json"},
            {"name": "Heavy Uniform (700 vol)", "file": "anon_1_6_700_0.6_uni.json"},
        ],
        "cmd_template": "python runexp.py --road_net 1_6 -uniform --rounds {rounds}"
    }
}

def print_paper_overview():
    print("=" * 90)
    print("                EXPERIMENTS DEFINED IN PRESSLIGHT PAPER (KDD 2019)                   ")
    print("=" * 90)
    for suite_key, suite in PAPER_BENCHMARKS.items():
        print(f"\n[{suite_key}] - {suite['description']}")
        print(f"  Target Topology: {suite.get('topology', 'Multiple')}")
        if "runs" in suite:
            for r in suite["runs"]:
                att_str = f"(Paper Target ATT: {r['paper_att']:.2f}s)" if "paper_att" in r else ""
                print(f"    * {r['name']:<20} {att_str}")
        elif "variants" in suite:
            for v in suite["variants"]:
                print(f"    * Mode {v['mode']}: {v['name']:<35} (HF: {v['paper_hf']:.1f}s, HP: {v['paper_hp']:.1f}s)")
        elif "topologies" in suite:
            for t in suite["topologies"]:
                print(f"    * Network {t['net']:<8} (Paper Target ATT: HF={t['paper_hf']:.2f}s, HP={t['paper_hp']:.2f}s)")
    print("=" * 90)

def main():
    parser = argparse.ArgumentParser(description="Reimplement & run experiments defined in PressLight paper.")
    parser.add_argument("--suite", type=str, default="overview",
                        choices=["overview", "synthetic", "realworld", "ablation", "scalability", "greenwave", "all"],
                        help="Which experiment suite to run.")
    parser.add_argument("--rounds", type=int, default=300, help="Number of training rounds (default: 300)")
    parser.add_argument("--dry_run", action="store_true", help="Print execution commands without running.")
    args = parser.parse_args()

    if args.suite == "overview":
        print_paper_overview()
        print("\nTo run a specific experiment suite, use:")
        print("  python reproduce_presslight_experiments.py --suite synthetic    # 1x6 Synthetic (Table 4)")
        print("  python reproduce_presslight_experiments.py --suite realworld    # NYC Manhattan 16x1 (Table 4)")
        print("  python reproduce_presslight_experiments.py --suite ablation     # LIT vs PressLight (Table 5)")
        print("  python reproduce_presslight_experiments.py --suite scalability  # 1x10, 1x20, 3x3 (Table 6)")
        print("  python reproduce_presslight_experiments.py --suite greenwave    # Uni-directional (Sec 6.6)")
        return

    commands = []
    if args.suite in ["synthetic", "all"]:
        s = PAPER_BENCHMARKS["Table4_Synthetic_1_6"]
        for r in s["runs"]:
            commands.append(f"python runexp.py --road_net 1_6 --volume {r['vol']} --suffix {r['ratio']} -syn --rounds {args.rounds}")

    if args.suite in ["realworld", "all"]:
        commands.append(f"python runexp.py --road_net 16_1 -newyork --rounds {args.rounds}")

    if args.suite in ["ablation", "all"]:
        for mode in [0, 1, 3]:
            commands.append(f"python runexp.py --road_net 1_6 --volume 700 --mode {mode} -syn --rounds {args.rounds}")

    if args.suite in ["scalability", "all"]:
        for net in ["1_10", "1_20", "3_3"]:
            commands.append(f"python runexp.py --road_net {net} --volume 700 -syn --rounds {args.rounds}")

    if args.suite in ["greenwave", "all"]:
        commands.append(f"python runexp.py --road_net 1_6 -uniform --rounds {args.rounds}")

    print(f"\n[EXECUTION PLAN] Generated {len(commands)} experiment runs:")
    for i, cmd in enumerate(commands, 1):
        print(f"  {i}. {cmd}")

    if args.dry_run:
        print("\n[DRY RUN] Commands listed above. Exiting without execution.")
        return

    print("\nStarting execution...")
    for i, cmd in enumerate(commands, 1):
        print(f"\n>>> [{i}/{len(commands)}] Running: {cmd}")
        subprocess.run(cmd, shell=True, check=True)

if __name__ == "__main__":
    main()
