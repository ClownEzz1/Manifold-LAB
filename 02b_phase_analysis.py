import json
import numpy as np
from ripser import ripser
from persim import wasserstein

MODES = ["normal", "endogenous_loop", "hallucination", "semantic_collapse", "null_walk"]
LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36]

def persistent_entropy(dgm: np.ndarray) -> float:
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return 0.0
    lt = finite[:, 1] - finite[:, 0]
    lt = lt[lt > 1e-9]
    if len(lt) == 0:
        return 0.0
    p = lt / np.sum(lt)
    return float(-np.sum(p * np.log(p)))

def betti_curve_area(dgm: np.ndarray, max_eps: float = 1.0) -> float:
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return 0.0
    return float(np.sum(np.clip(finite[:, 1], 0, max_eps) - np.clip(finite[:, 0], 0, max_eps)))

def main():
    data = np.load("deep_scan_data.npz")
    with open("deep_scan_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    report = {"layers": LAYERS, "modes": {}}
    dgms_L27 = {}

    for mode in MODES:
        print(f"\n=== LAYER TOMOGRAPHY: {mode.upper()} ===")
        report["modes"][mode] = {"tokens": meta["modes"][mode]["tokens"], "profile": {}}

        for L in LAYERS:
            D_cos = data[f"{mode}_L{L}_dist"]
            res = ripser(D_cos, maxdim=2, distance_matrix=True)
            dgms = res["dgms"]
            if L == 27:
                dgms_L27[mode] = dgms

            e1 = persistent_entropy(dgms[1])
            e2 = persistent_entropy(dgms[2]) if len(dgms) > 2 else 0.0
            bca1 = betti_curve_area(dgms[1])
            max_h1 = float(np.max(dgms[1][:, 1] - dgms[1][:, 0])) if len(dgms[1]) > 0 else 0.0

            report["modes"][mode]["profile"][str(L)] = {
                "E1": round(e1, 4),
                "E2": round(e2, 4),
                "BCA1": round(bca1, 4),
                "max_H1": round(max_h1, 4),
                "n_H1": int(len(dgms[1])),
                "n_H2": int(len(dgms[2])) if len(dgms) > 2 else 0
            }
            if L in (0, 6, 15, 27, 36):
                print(f"  L{L:02d} | H1={len(dgms[1]):3d} (Max={max_h1:.3f}, BCA1={bca1:.2f}) | E1={e1:.3f}, E2={e2:.3f}")

    print("\n=== WASSERSTEIN DISTANCE MATRIX AT LAYER 27 (H1) ===")
    w_matrix = {}
    for m1 in MODES:
        w_matrix[m1] = {}
        row_str = f"{m1:18s} |"
        for m2 in MODES:
            w = float(wasserstein(dgms_L27[m1][1], dgms_L27[m2][1]))
            w_matrix[m1][m2] = round(w, 4)
            row_str += f" {w:6.3f} |"
        print(row_str)
    report["wasserstein_L27_H1"] = w_matrix

    print("\n=== METRIC SENSITIVITY CHECK (L27: COSINE vs SPHERICAL L2) ===")
    for mode in MODES:
        D_cos = data[f"{mode}_L27_dist"]
        D_l2 = np.sqrt(np.maximum(2.0 * D_cos, 0.0))
        dgm_l2 = ripser(D_l2, maxdim=1, distance_matrix=True)["dgms"][1]
        e1_cos = report["modes"][mode]["profile"]["27"]["E1"]
        e1_l2 = persistent_entropy(dgm_l2)
        print(f"  {mode:18s} -> E1(Cosine)={e1_cos:.4f} | E1(L2)={e1_l2:.4f} | Delta={abs(e1_cos-e1_l2):.4f}")

    with open("phase_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n[DONE] Saved 'phase_analysis_report.json'.")

if __name__ == "__main__":
    main()
