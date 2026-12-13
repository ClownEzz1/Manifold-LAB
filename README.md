TDA Circuit Breaker: Real-Time Topological Monitoring & Rescue for LLMs

Live 3D WebGL Inspector: rnd-portfolio-1.vercel.app/labs/qwen-tda
Research Portfolio: rnd-portfolio-1.vercel.app

Overview

This repository implements a real-time Topological Data Analysis (TDA) Circuit Breaker for Large Language Models. Instead of relying on heavy external guardrail classifiers, the system monitors the intrinsic geometry of hidden-state trajectories on the unit hypersphere \(\mathbb{S}^{D-1}\) using persistent homology (Vietoris–Rips filtration).
Tested on Qwen2.5-3B-Instruct (\(\mathbb{R}^{2048}\)), the topological detector computes 1D persistent homology (\(H_{1}\)) over sliding token windows with a 2.2–2.25 ms latency (ripser), detecting degenerative repetition loops before text collapse and dynamically intervening in the sampling loop to rescue generation.

Key Results

• Low-Latency Online Detection: 2.25 ms Ripser computation overhead on a 75-token sliding window (Layer 27).
• Closed-Loop Generation Rescue: Adaptive baseline calibration (steps 75–100) detects topological anomalies (\(\max H_1 / \mu_{H_1} > 1.40\) or \(\text{BCA}_1 / \mu_{\text{BCA}} < 0.60\)) and triggers a 25-token corrective sampling shock (repetition_penalty = 1.38, temperature = 0.85).
• Geodesic Null Control: Validated against an isotropic geodesic random walk on \(\mathbb{S}^{2047}\) matching exact step-wise angular velocities and \(L_{2}\) norms, confirming that topological signatures capture genuine semantic structure rather than raw vector drift.
• Formal Verification (Lean 4): Core metric stability bounds (\(\Delta E_1 \le 0.0088\) under \(\mathbb{Z}_{2}\) coefficients) are machine-verified in Lean 4 from scratch (Init only, zero mathlib dependencies, zero sorry).

Repository Structure

Показать код
Скачать диаграмму в формате SVG

Experimental Pipeline


1. Hidden-State Extraction & Geodesic Null Model (1_extract_trajectories.py)

Extracts token-by-token hidden states across 13 layers (L00 to L36) of Qwen/Qwen2.5-3B-Instruct under four generation regimes plus a spherical null baseline:
• normal — standard mathematical reasoning (temp=0.65, rep_penalty=1.12)
• endogenous_loop — induced attractor looping (temp=0.25, rep_penalty=0.80)
• hallucination — prompt querying a fabricated mathematical theorem (temp=0.30)
• semantic_collapse — high-entropy sampling breakdown (temp=3.20)
• null_walk — synthetic geodesic random walk on \(\mathbb{S}^{2047}\) preserving reference step angles and norms

2. Offline Homology & Wasserstein Analysis (2_offline_tda_wasserstein.py)

Computes persistence diagrams (\(H_0, H_1, H_2\)) via ripser and quantifies topological divergence across layers using:
• Persistent Entropy (\(E_1, E_2\))
• Betti Curve Area (\(\text{BCA}_{1}\))
• Pairwise 1-Wasserstein Distances between persistence diagrams at Layer 27

3. Closed-Loop Circuit Breaker (3_online_circuit_breaker.py)

Runs inline during autoregressive token generation (past_key_values cache) on Layer 27 (WINDOW = 75, CHECK_EVERY = 4). Upon detecting loop formation during a multi-step proof (Picard–Lindelöf theorem), the controller temporarily overrides sampling hyperparameters to escape the limit cycle and complete the derivation.

Quick Start


Installation

bash
pip install torch transformers numpy scikit-learn ripser persim
Используйте код с осторожностью.

Run the Pipeline

bash
# Step 1: Extract hidden-state cosine distance matrices and 3D PCA projections
python 1_extract_trajectories.py

# Step 2: Compute persistent entropy, Betti areas, and Wasserstein distances
python 2_offline_tda_wasserstein.py

# Step 3: Run the real-time TDA Circuit Breaker during generation
python 3_online_circuit_breaker.py
Используйте код с осторожностью.

Author

Pavel Khalimonchik — Independent Researcher (Minsk, Belarus)
Computational Mathematics, Topological Data Analysis, 3D Physics & Lean 4 Formal Verification.
