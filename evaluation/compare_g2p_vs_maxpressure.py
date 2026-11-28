import json
import math
import os
import sys
import numpy as np

def run_simulation(net="1_4_asym", flow="anon_1_4_asym_300_0.3_synthetic.json", mode="G2P", horizon=166.65, min_green=10, yellow_time=3, total_time=3600):
    import cityflow

    base_dir = "/home/kureiji/Study/RL/presslight-2"
    data_dir = os.path.join(base_dir, f"data/template_lsr/{net}")
    roadnet_path = os.path.join(data_dir, f"roadnet_{net}.json")
    flow_path = os.path.join(data_dir, flow)

    # Read flow file to know total vehicles
    with open(flow_path, "r") as f:
        flow_data = json.load(f)
    total_vehicles_defined = len(flow_data)

    # Read roadnet to compute road lengths and intersection topology
    with open(roadnet_path, "r") as f:
        roadnet = json.load(f)

    # Compute lane lengths
    lane_length = {}
    for road in roadnet["roads"]:
        p1 = road["points"][0]
        p2 = road["points"][1]
        length = math.sqrt((p2["x"] - p1["x"])**2 + (p2["y"] - p1["y"])**2)
        for i in range(len(road["lanes"])):
            lane_length[f"{road['id']}_{i}"] = length

    # Identify signalized intersections and their phases
    intersections = {}
    for inter in roadnet["intersections"]:
        if inter.get("virtual", False):
            continue
        inter_id = inter["id"]
        # Candidate phases 1, 2, 3, 4 (Phase 0 is all-red / yellow)
        # Phase 1: WT_ET (0), Phase 2: NT_ST (1), Phase 3: WL_EL (2), Phase 4: NL_SL (3)
        phase_movements = {1: [], 2: [], 3: [], 4: []}
        for p_idx in [1, 2, 3, 4]:
            if p_idx < len(inter["trafficLight"]["lightphases"]):
                avail_links = inter["trafficLight"]["lightphases"][p_idx]["availableRoadLinks"]
                for rl_idx in avail_links:
                    rl = inter["roadLinks"][rl_idx]
                    if rl["type"] == "turn_right":
                        continue
                    for ll in rl["laneLinks"]:
                        in_l = f"{rl['startRoad']}_{ll['startLaneIndex']}"
                        out_l = f"{rl['endRoad']}_{ll['endLaneIndex']}"
                        phase_movements[p_idx].append((in_l, out_l))
        intersections[inter_id] = {
            "phases": phase_movements,
            "current_phase": 1,
            "target_phase": 1,
            "timer": 0,
            "in_yellow": False
        }

    # Generate CityFlow config
    cfg = {
        "interval": 1.0,
        "seed": 42,
        "dir": data_dir + "/",
        "roadnetFile": f"roadnet_{net}.json",
        "flowFile": flow,
        "rlTrafficLight": True,
        "laneChange": False,
        "saveReplay": False,
        "roadnetLogFile": "replay_roadnet.json",
        "replayLogFile": "replay.txt"
    }
    cfg_path = os.path.join(data_dir, f"cfg_eval_{mode}.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)

    eng = cityflow.Engine(cfg_path, thread_num=1)

    # Initialize all lights to phase 1
    for inter_id in intersections:
        eng.set_tl_phase(inter_id, 1)

    vehicle_enter_time = {}
    vehicle_leave_time = {}
    last_active_vehicles = set()
    queue_records = []

    for step in range(total_time):
        current_time = eng.get_current_time()
        lane_vehicles = eng.get_lane_vehicles()
        lane_waiting = eng.get_lane_waiting_vehicle_count()
        vehicle_distances = eng.get_vehicle_distance()

        current_active = set()
        for l, vehs in lane_vehicles.items():
            for v in vehs:
                current_active.add(v)
                if v not in vehicle_enter_time:
                    vehicle_enter_time[v] = current_time

        # Check vehicles that just left
        for v in last_active_vehicles - current_active:
            vehicle_leave_time[v] = current_time

        last_active_vehicles = current_active

        # Total waiting queue at this step
        total_waiting_now = sum(lane_waiting.values())
        queue_records.append(total_waiting_now)

        # Update intersection signals
        for inter_id, info in intersections.items():
            info["timer"] += 1
            if info["in_yellow"]:
                if info["timer"] >= yellow_time:
                    # Switch to target phase
                    info["current_phase"] = info["target_phase"]
                    info["in_yellow"] = False
                    info["timer"] = 0
                    eng.set_tl_phase(inter_id, info["current_phase"])
            else:
                if info["timer"] >= min_green:
                    # Time to make a decision across candidate phases
                    phase_pressures = {}
                    for p_idx in [1, 2, 3, 4]:
                        movements = info["phases"][p_idx]
                        total_p = 0
                        for in_lane, out_lane in movements:
                            out_wait = lane_waiting.get(out_lane, 0)
                            if mode == "Standard_MP":
                                # Standard MaxPressure: count ALL vehicles on incoming lane
                                in_q = len(lane_vehicles.get(in_lane, []))
                            elif mode == "G2P":
                                # G2P: count only vehicles within horizon (Lmax)
                                in_q = 0
                                l_len = lane_length.get(in_lane, 300.0)
                                for v in lane_vehicles.get(in_lane, []):
                                    v_dist = vehicle_distances.get(v, 0.0)
                                    dist_to_stop = l_len - v_dist
                                    if dist_to_stop <= horizon:
                                        in_q += 1
                            total_p += (in_q - out_wait)
                        phase_pressures[p_idx] = total_p

                    # Pick phase with max pressure
                    best_phase = max(phase_pressures, key=phase_pressures.get)
                    if best_phase != info["current_phase"]:
                        # Switch to yellow first
                        info["target_phase"] = best_phase
                        info["in_yellow"] = True
                        info["timer"] = 0
                        eng.set_tl_phase(inter_id, 0)

        eng.next_step()

    # Determine vehicles that completed vs trapped
    all_active_vehicles = set()
    for vehs in eng.get_lane_vehicles().values():
        all_active_vehicles.update(vehs)

    completed_travel_times = []
    for v, t_leave in vehicle_leave_time.items():
        if v in vehicle_enter_time:
            completed_travel_times.append(t_leave - vehicle_enter_time[v])

    avg_travel_time = np.mean(completed_travel_times) if completed_travel_times else 0.0

    num_completed = len(completed_travel_times)
    trapped_count = total_vehicles_defined - num_completed
    completion_rate = (num_completed / total_vehicles_defined) * 100

    avg_queue = np.mean(queue_records)
    max_queue = np.max(queue_records)
    final_queue = queue_records[-1]

    # Clean up config
    if os.path.exists(cfg_path):
        os.remove(cfg_path)

    return {
        "mode": mode,
        "total_defined": total_vehicles_defined,
        "entered": len(vehicle_enter_time),
        "completed": num_completed,
        "trapped": trapped_count,
        "completion_rate": completion_rate,
        "avg_tt": avg_travel_time,
        "avg_queue": avg_queue,
        "max_queue": max_queue,
        "final_queue": final_queue
    }

if __name__ == "__main__":
    experiments = [
        ("1_4_asym", "anon_1_4_asym_300_0.3_synthetic.json", "1x4 Asymmetric Grid (300 vol, 0.3 turn)"),
        ("2_2_asym", "anon_2_2_asym_300_0.3_synthetic.json", "2x2 Asymmetric Grid (300 vol, 0.3 turn)")
    ]

    for net, flow, title in experiments:
        print("\n" + "=" * 80)
        print(f"RUNNING EXPERIMENT REPLICATION ON: {title}")
        print("Testing Standard Max-Pressure vs G2P Control (Eq. 9 from paper)")
        print("=" * 80 + "\n")

        print(f"[1/2] Running Standard Max-Pressure (All-vehicle counting) on {net}...")
        res_mp = run_simulation(net=net, flow=flow, mode="Standard_MP")
        print("      Standard MP finished.")

        print(f"\n[2/2] Running G2P Control (Horizon Lmax = 166.65m) on {net}...")
        res_g2p = run_simulation(net=net, flow=flow, mode="G2P", horizon=166.65)
        print("      G2P Control finished.\n")

        print("=" * 80)
        print(f"               HEAD-TO-HEAD RESULTS: {net.upper()}              ")
        print("=" * 80)
        print(f"{'Metric':<35} | {'Standard MaxPressure':<20} | {'G2P Control (Paper)':<20}")
        print("-" * 80)
        print(f"{'Total Vehicles Defined':<35} | {res_mp['total_defined']:<20} | {res_g2p['total_defined']:<20}")
        print(f"{'Vehicles Completed Trip':<35} | {res_mp['completed']:<20} | {res_g2p['completed']:<20}")
        print(f"{'Vehicles Trapped in Gridlock':<35} | {res_mp['trapped']:<20} | {res_g2p['trapped']:<20}")
        print(f"{'Completion Rate (%)':<35} | {res_mp['completion_rate']:<19.1f}% | {res_g2p['completion_rate']:<19.1f}%")
        print(f"{'Average Travel Time (ATT in sec)':<35} | {res_mp['avg_tt']:<19.2f}s | {res_g2p['avg_tt']:<19.2f}s")
        print(f"{'Average Queue Length (vehicles)':<35} | {res_mp['avg_queue']:<20.1f} | {res_g2p['avg_queue']:<20.1f}")
        print(f"{'Max Queue Spike':<35} | {res_mp['max_queue']:<20} | {res_g2p['max_queue']:<20}")
        print(f"{'Final Trapped Queue (t=3600s)':<35} | {res_mp['final_queue']:<20} | {res_g2p['final_queue']:<20}")
        print("=" * 80)

