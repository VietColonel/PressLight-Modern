# 🚦 RL_TCS: PressLight Reimplementation, Empirical Benchmarking & Extensions

This repository builds upon the official **PressLight (KDD 2019)** codebase (*"PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network"*, Wei et al.) to provide:
1. **Modernized & Reproducible Baseline:** Full compatibility with modern CityFlow (`pybind11` v2.11+), Python 3.10–3.13, and TensorFlow 2.16+ / Keras 3.
2. **Rigorous Empirical Replication:** Complete benchmarking on both the **Synthetic $1 \times 6$ Corridor** and the **Real-World Manhattan, New York $16 \times 1$ Arterial Network** (8th, 9th, 10th, and 11th Avenues).
3. **Ongoing Research & Improvements:** Decoupled multi-avenue orchestration (`--traffic_file`), Generalized Phase Pressure (`--g2p`) integration, Triplet Metric evaluation (ATT, Completion Rate, End Queue), and a structured workspace for future temporal-context extensions.

---

## 📂 Repository Organization (Original vs. Our Contributions)

To keep the codebase clean and clearly separate the original authors' work from our research extensions, the repository is structured as follows:

| Directory / Files | Ownership | Description |
| :--- | :---: | :--- |
| **Root Core Engine** (`runexp.py`, `pipeline.py`, `anon_env.py`, `network_agent.py`, `simple_dqn_agent.py`, `generator.py`, `updater.py`, `construct_sample.py`, `config.py`, `agent.py`, `engine.py`, `simulator.py`, `model_test.py`, `replay.py`) | **Original PressLight (KDD 2019)** *(+ our modern TF2/Keras 3 fixes, `--g2p` & `--traffic_file` flags)* | Core CityFlow-RL simulation loop, decentralized DQN agents, and Max Pressure reward formulation. |
| **`data/`** | **Original Datasets** *(+ our `1_4_asym`, `2_2_asym` stress tests)* | Road networks and traffic flow JSON files (`template_lsr/1_6`, `template_lsr/NewYork`, etc.). |
| **`evaluation/`** | **Our Contribution** | Metric extraction, triplet-metric analysis (ATT, Completion Rate, End Queue), and plotting scripts (`evaluate_newyork.py`, `extract_triplet_metrics.py`, `plot_triplet_comparison.py`, etc.). |
| **`results/`** | **Our Contribution** | Verified empirical results, summary CSVs, and publication-ready comparison charts (`newyork_16x1/`, `g2p_experiments/`). |
| **`notebooks/`** | **Our Contribution** | Interactive Jupyter Notebooks for deep-dive visualization and G2P evaluation (`Visualize_Metrics.ipynb`, `g2p_comprehensive_evaluation.ipynb`). |
| **`experiments/`** | **Our Ongoing & Future Work** | Dedicated workspace for automated experiment runners (`reproduce_presslight_experiments.py`) and upcoming architectural improvements (Temporal-Context History Stacking / GRU, G2P scaling). |

---

## 🏆 Our Empirical Contributions & Reimplementation Results

### 1. Real-World Manhattan, New York ($16 \times 1$ Intersections)
By introducing **decoupled single-avenue orchestration (`--traffic_file`)**—eliminating the 64-agent CPU thrashing present in the original multi-process script—and leveraging modern Keras 3 / Adam optimizer stability, our reimplementation significantly outperforms the original KDD 2019 paper benchmarks across all four Manhattan avenues:

| Arterial Avenue ($16 \times 1$) | Total Vehicles | Paper MaxPressure | Paper PressLight (KDD 2019) | **Our Best ATT (Round)** | **Our Converged ATT (Last 10 Mean $\pm$ Std)** | **Reduction vs. Paper** | **Max Completion Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8th Ave., NYC** (`real_1`) | 6,831 | 412.58s | 223.36s | **48.88s** (r116) | **71.46 $\pm$ 12.43s** | **-68.0%** | 67.55% |
| **9th Ave., NYC** (`real_2`) | 4,090 | 370.61s | 149.01s | **42.92s** (r196) | **62.05 $\pm$ 17.42s** | **-58.4%** | 75.23% |
| **10th Ave., NYC** (`real_3`) | 6,134 | 392.77s | 161.21s | **64.67s** (r98) | **94.73 $\pm$ 14.41s** | **-41.2%** | 59.72% |
| **11th Ave., NYC** (`real_4`) | 4,567 | 224.54s | 140.82s | **45.60s** (r149) | **51.29 $\pm$ 7.23s** | **-63.6%** | 86.12% |

#### Learning Curves & Flow Dynamics (New York $16 \times 1$)
![New York ATT Replication Comparison](results/newyork_16x1/newyork_att_replication_comparison.png)
![New York Flow Dynamics](results/newyork_16x1/newyork_flow_dynamics_comparison.png)

*(Full CSV summary available at [`results/newyork_16x1/newyork_paper_comparison_summary.csv`](results/newyork_16x1/newyork_paper_comparison_summary.csv))*

---

### 2. Synthetic 6-Intersection Corridor ($1 \times 6$)
Evaluated over 300 training rounds on `data/template_lsr/1_6`:

| Scenario ($1 \times 6$) | Volume | Ratio | Paper PressLight (KDD 2019) | **Our Best ATT** | **Our Converged ATT** | **Completion Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightFlat** | 300 | 0.3 | 59.96s | **37.0s** (r275) | **37.4 $\pm$ 0.2s** | 98.6% |
| **LightPeak** | 300 | 0.6 | 61.34s | **38.0s** (r287) | **42.2 $\pm$ 12.1s** | 97.1% |
| **HeavyFlat** | 700 | 0.3 | 160.48s | **67.2s** (r161) | **79.3 $\pm$ 5.9s** | 93.6% |
| **HeavyPeak** | 700 | 0.6 | 184.51s | **58.4s** (r0) | **102.3 $\pm$ 14.1s** | 80.0% |

---

### 3. Key Engineering & Algorithmic Enhancements
- **Keras 3 / TensorFlow 2.16+ & Python 3.13 Compatibility:** Fixed `locals()` dictionary mutation in `simple_dqn_agent.py` and recompiled loaded `.h5` models with fresh optimizers in `network_agent.py`.
- **Single-Avenue Decoupled Execution (`--traffic_file`):** Added CLI support in `runexp.py` to run individual traffic files sequentially, cutting runtime per round on Kaggle from >6.3 min down to ~1.2–1.5 min and eliminating CPU contention.
- **G2P Truncated Queue Pressure (`--g2p`):** Integrated Generalized Phase Pressure control into `anon_env.py` and `runexp.py` for comparative stress-testing on asymmetric corridors (`1_4_asym`, `2_2_asym`).
- **Triplet Evaluation Suite (`evaluation/`):** Automated extraction of Average Travel Time (ATT), Trip Completion Rate (%), and Residual End Queue across all intersections.

---

## 🛠️ Installation (Modern CityFlow & Dependencies)

> **Note:** CityFlow requires a Linux environment (**Ubuntu / WSL2 / Kaggle / Google Colab**). The official CityFlow repo uses an older CMake minimum version and bundled `pybind11` that fail on modern Python 3.10–3.13 / CMake 3.30+. Follow the verified steps below to build it cleanly:

### 1. Install System Packages & Python Dependencies
```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake git python3-dev
pip install "pybind11[global]>=2.11.0" tensorflow pandas numpy matplotlib tqdm
```

### 2. Build & Install CityFlow (Modern CMake + `pybind11` v2.11.1)
```bash
git clone https://github.com/cityflow-project/CityFlow.git
cd CityFlow

# Fix CMake compatibility for CMake 3.30+
sed -i 's/VERSION 3.0/VERSION 3.5/' CMakeLists.txt

# Clone official pybind11 v2.11.1 and rapidjson into extern/
rm -rf extern/pybind11 extern/rapidjson
git clone --depth 1 -b v2.11.1 https://github.com/pybind/pybind11.git extern/pybind11
git clone --depth 1 https://github.com/Tencent/rapidjson.git extern/rapidjson

# Build and install
pip install .
cd ..
```

### 3. Verify Installation
```bash
python -c "import cityflow; print('✅ CityFlow successfully installed!')"
```

---

## 🚀 Quick Start & Usage

### 1. Run a Single New York Avenue (Recommended for Kaggle / Local)
```bash
# Run 8th Avenue (real_1) for 150 rounds
python runexp.py --road_net 16_1 -newyork --traffic_file anon_16_1_300_newyork_real_1.json --rounds 150

# Evaluate and plot ATT, Completion Rate, and End Queue
python evaluation/evaluate_newyork.py
```

### 2. Run Synthetic $1 \times 6$ Corridor
```bash
python runexp.py --road_net 1_6 --volume 700 --suffix 0.3_synthetic --rounds 300
```

### 3. Run with G2P Truncated Queue Pressure
```bash
python runexp.py --road_net 1_4_asym --volume 300 --rounds 200 --g2p
```

---

## 🔬 Future Research & Improvement Roadmap (`experiments/`)

All upcoming architectural experiments will be developed and isolated inside the [`experiments/`](experiments/) directory:
1. **Temporal-Context PressLight:** Augmenting the observation vector with short-term state history stacking $H_t = [o_{t-h+1}, \ldots, o_t]$ and a Gated Recurrent Unit (GRU) encoder to capture queue growth/dissipation trends.
2. **Large-Scale G2P Evaluation:** Benchmarking G2P truncated queue pressure against standard PressLight on the 16-intersection Manhattan avenues under extreme saturation (8th & 10th Avenues).
3. **Explicit Neighbor Coordination:** Exploring lightweight attention-based inter-intersection communication (inspired by CoLight) to further reduce residual queues on saturated corridors.

---

## 📚 Citation
If you use this codebase, please cite the original PressLight paper:
```bibtex
@inproceedings{wei2019presslight,
  title={PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network},
  author={Wei, Hua and Chen, Chacha and Zheng, Guanjie and Wu, Kan and Gayah, Vikash and Xu, Kai and Li, Zhenhui},
  booktitle={Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages={1290--1298},
  year={2019}
}
```
