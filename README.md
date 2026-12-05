# 🏦 Bank Account Fraud Detection: From "Objective over Architecture" (`v1.0`) to Chronological Hybrid Representations (`v2.0`)

**Researcher:** Shehbaz Makhmoor Ali (BS Data Science)  
**Institution:** Air University, Islamabad  

## 📌 Project Overview
This repository progresses across two research milestones on the **NeurIPS 2022 Bank Account Fraud (BAF) Dataset** (`Base.csv`: 1,000,000 synthetic banking applications, 32 columns, ~1.1% fraud prevalence / 99-to-1 class imbalance):

1. **`v1.0` — Baseline Replication:** Independently replicates the December 2025 MDPI research paper *"Objective over Architecture: Fraud Detection Under Extreme Imbalance in Bank Account Opening"* (`MDPI_Objective_over_Architecture_2025.pdf`, included in the root directory). Validates that applying a static cost-sensitive penalty (`89.67`) achieves strong fraud recall (`81.0%`), while exposing a severe **4.0% precision bottleneck** (~24 false alarms per true fraud).
2. **`v2.0` — Chronological Hybrid Framework & Focal Optimization:** Challenges the conclusion that static objective weighting alone suffices. We demonstrate that random 80/20 splitting masks a **+68.6%** surge in fraud prevalence over time (`0.875%` in Month 2 to `1.475%` in Month 7), under which unaugmented GRU degrades to `0.1344` PR-AUC (`3.70%` precision). By combining **pre-imputation missingness & banking behavioral ratios**, **legitimate-only unsupervised anomaly representations (Isolation Forest + PyTorch Denoising Autoencoder)**, and **Binary Focal Loss ($\alpha=0.85, \gamma=2.0$)**, `v2.0` elevates CatBoost to **`0.2228` PR-AUC** (`55.53%` recall at `5%` FPR) and LightGBM to **`7.25%` precision** at ~77% recall.

---

## ⚙️ Milestone 1 (`v1.0`): Baseline Replication

### Methodology & Preprocessing Pipeline
1. **Data Partitioning:** Stratified random 80/20 split (800,000 train / 200,000 test) preserving the 1.1% fraud ratio.
2. **Imputation:**
   - *Numerical:* Median imputation (replacing `-1` missing indicators).
   - *Categorical:* Constant imputation (replacing missing values with `__missing__`).
3. **Encoding & Scaling:** One-Hot Encoding for categorical variables (`device_os`, `housing_status`, etc.) and Standard Scaling for numerical variance.
4. **The Objective (Class Weighting):** A static penalty factor of **89.67** applied to the loss function to heavily penalize False Negatives.

### 📊 Replication Results (`v1.0` Random 80/20 Split)

| Architecture | Objective Penalty | PR-AUC | Fraud Recall | Precision |
| :--- | :--- | :---: | :---: | :---: |
| **Deep Learning (GRU)** | Static (`89.67`) | **0.1548** | **81.0%** | 4.0% |
| **LightGBM** | Static (`89.67`) | 0.1482 | 79.0% | 4.0% |

---

## 🚀 Milestone 2 (`v2.0`): Chronological Hybrid Representations & Focal Optimization

### Leakage-Free `v2.0` Pipeline
1. **Strict Chronological Evaluation (`M0–5` $\rightarrow$ `M6` $\rightarrow$ `M7`):** Trains on Months 0–5 (`794,989` rows; `1.025%` fraud), calibrates early stopping and decision thresholds ($\tau_{\text{Rec80}}$, $\tau_{\text{FPR5}}$) strictly on Month 6 (`108,168` rows; `1.341%` fraud), and evaluates out-of-time on Month 7 (`96,843` rows; `1.475%` fraud). The `month` index is excluded from model inputs.
2. **Pre-Imputation Missingness & Banking Ratios:** Extracts row-wise sentinel `-1` counts (`row_missing_count` and `is_missing_*`) *prior* to median imputation to preserve synthetic-identity sparsity signals, alongside velocity burst (`velocity_6h / velocity_24h`), financial stress (`proposed_credit_limit / income`), and identity friction ratios.
3. **Legitimate-Only Unsupervised Manifold Extraction:** Fits an **Isolation Forest** and a **PyTorch Denoising Autoencoder (DAE)** exclusively on legitimate Months 0–5 applications (`786,838` rows) to extract `if_anomaly_score`, `dae_recon_mse`, and latent centroid L2 distance (`dae_latent_l2`) with zero label leakage.
4. **Binary Focal Loss ($\alpha = 0.85, \gamma = 2.0$):** Suppresses easy-negative gradient domination so GBDTs and neural networks exploit subtle cross-feature interactions.

### 📊 5-Stage Chronological Ablation Results (Month 7 Out-of-Time Test Set)

| Ablation Stage | Features | Objective | LightGBM PR-AUC / Rec@5%FPR | CatBoost PR-AUC / Rec@5%FPR | GRU PR-AUC / Prec@~80%Rec |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A1:** Base Features (`v1.0` set) | 51 | Weight (`89.67`) | `0.2078` / `47.55%` | `0.2184` / `54.97%` | `0.1344` / `3.70%` |
| **A2:** + Domain & Missingness | 65 | Weight (`89.67`) | `0.2020` / `46.08%` | `0.2183` / `54.97%` | `0.1594` / `5.17%` |
| **A3:** + Isolation Forest | 66 | Weight (`89.67`) | `0.1961` / `50.98%` | `0.2192` / **`56.44%`** | `0.1172` / `4.45%` |
| **A4:** + PyTorch DAE (Full Hybrid) | 68 | Weight (`89.67`) | `0.2059` / `48.81%` | `0.2153` / `53.71%` | `0.1614` / `5.22%` |
| **A5:** Full Hybrid + **Focal Loss** | 68 | Focal (`0.85, 2.0`) | **`0.2154`** / **`54.90%`** | **`0.2228`** / `55.53%` | **`0.1665`** / **`5.61%`** |

![Ablation Progression](results/fig1_ablation_progression.png)

### 🏆 Key Scientific Findings (`v2.0`)
- **Architectural Inversion Under Temporal Drift:** Under realistic chronological testing (`A1`), unaugmented GRU drops to `0.1344` PR-AUC (`3.70%` precision), whereas axis-aligned GBDTs (**CatBoost `0.2184`**, **LightGBM `0.2078`**) remain resilient against shifting monthly fraud rates (`0.875%` $\rightarrow$ `1.475%`).
- **Hybrid Representations + Focal Loss Synergy:** Replacing static `89.67` weighting with Binary Focal Loss (`A5`) achieves peak PR-AUC across **all three model families simultaneously** (`0.2228` CatBoost, `0.2154` LightGBM, `0.1665` GRU), lifting LightGBM alert precision to **7.25%** at ~77% recall (nearly double `v1.0`) and GRU precision by **+51.6%** (`3.70%` $\rightarrow$ `5.61%`).
- **TreeSHAP Explainability:** Engineered domain/missingness features (`13.8%`) and legitimate-only DAE/IF anomaly scores (`2.4%`) drive **16.2%** of total model attribution, with `is_missing_prev_address_months_count` (Rank #8) and `row_missing_count` (Rank #11) outperforming `velocity_4w`, `bank_branch_count_8w`, and `credit_risk_score`.
- **Camouflaged vs. High-Sparsity Fraud Archetypes:** Error profiling at the 5% FPR threshold reveals that missed ("stealth") frauds mimic legitimate form completeness (`row_missing_count = +0.276` vs. `+0.776` for caught frauds), yet exhibit a **3.4× higher Denoising Autoencoder reconstruction error** (`dae_recon_mse = +0.117` vs. `+0.034`).

![SHAP Explainability](results/fig2_shap_explainability.png)

---

## 📂 Repository Structure
- `notebooks/v2_chronological_hybrid_ablation.ipynb` — Complete `v2.0` GPU/memory-safe notebook (chronological split, domain features, DAE + Isolation Forest, 5-stage ablation, and TreeSHAP analysis).
- `results/v2_ablation_results.csv` — Full 15-run Month 7 chronological ablation benchmark metrics.
- `results/fig1_ablation_progression.png` — 300-DPI ablation progression across PR-AUC and Recall @ 5% FPR.
- `results/fig2_shap_explainability.png` — 300-DPI TreeSHAP top drivers and category attribution breakdown.
- `BAF_Replication.ipynb` — `v1.0` baseline replication Jupyter Notebook with EDA and evaluation outputs.
- `baf_replication.py` — Standalone Python script for `v1.0` baseline execution.
- `MDPI_Objective_over_Architecture_2025.pdf` — Original December 2025 reference research paper.
- `requirements.txt` — Required Python dependencies.

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/Shehbaz-Makhmoor-Ali/BAF-Fraud-Objective-Over-Architecture.git](https://github.com/Shehbaz-Makhmoor-Ali/BAF-Fraud-Objective-Over-Architecture.git)
   cd BAF-Fraud-Objective-Over-Architecture
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run `v1.0` Baseline:** Download the NeurIPS 2022 BAF dataset (`Base.csv`), place it in the root directory, and run `BAF_Replication.ipynb` or `baf_replication.py`.
4. **Run `v2.0` Chronological Hybrid Pipeline:** Open `notebooks/v2_chronological_hybrid_ablation.ipynb` in Google Colab or Kaggle (T4 GPU recommended); the notebook automatically fetches `Base.csv` via `kagglehub`, executes all 4 stages in `float32`/`int8`, and regenerates `results/v2_ablation_results.csv` and both 300-DPI figures.