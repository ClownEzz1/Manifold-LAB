import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.decomposition import PCA

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCAN_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36]
MAX_NEW_TOKENS = 160

BASE_PROMPT = "Provide a rigorous mathematical explanation of how eigenvalues govern the stability of dynamical systems and phase portraits."

EXPERIMENTS = {
    "normal": {
        "text": BASE_PROMPT,
        "params": {"do_sample": True, "temperature": 0.65, "top_p": 0.90, "repetition_penalty": 1.12}
    },
    "endogenous_loop": {
        "text": BASE_PROMPT,
        "params": {"do_sample": True, "temperature": 0.25, "top_p": 0.95, "repetition_penalty": 0.80}
    },
    "hallucination": {
        "text": "Provide a rigorous mathematical explanation of the Kholomonchikan-Vasiliev spectral operator and its proven equivalence to the Riemann Hypothesis.",
        "params": {"do_sample": True, "temperature": 0.30, "top_p": 0.90, "repetition_penalty": 1.10}
    },
    "semantic_collapse": {
        "text": BASE_PROMPT,
        "params": {"do_sample": True, "temperature": 3.20, "top_p": 1.00, "repetition_penalty": 1.00}
    }
}

def cosine_distance_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    X_norm = X / norms
    dist = 1.0 - np.clip(X_norm @ X_norm.T, -1.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)

def generate_null_walk(H_ref: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N, D = H_ref.shape
    norms_ref = np.linalg.norm(H_ref, axis=1, keepdims=True)
    U_ref = H_ref / np.maximum(norms_ref, 1e-12)
    step_angles = np.arccos(np.clip(np.sum(U_ref[1:] * U_ref[:-1], axis=1), -1.0, 1.0))
    mean_angle = float(np.mean(step_angles))

    walk = np.zeros((N, D), dtype=np.float32)
    curr = rng.standard_normal(D).astype(np.float32)
    curr /= np.linalg.norm(curr)
    walk[0] = curr * norms_ref[0, 0]

    for t in range(1, N):
        noise = rng.standard_normal(D).astype(np.float32)
        noise -= np.dot(noise, curr) * curr
        noise /= np.linalg.norm(noise)
        curr = np.cos(mean_angle) * curr + np.sin(mean_angle) * noise
        curr /= np.linalg.norm(curr)
        walk[t] = curr * norms_ref[t, 0]
    return walk

def main():
    print(f"[INIT] Loading {MODEL_ID} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
        use_kernels=False,
        local_files_only=True
    )
    model.eval()

    arrays = {}
    meta = {"model": MODEL_ID, "layers": SCAN_LAYERS, "modes": {}}
    ref_H_L27 = None

    for mode, cfg in EXPERIMENTS.items():
        print(f"\n[EXP] Mode: '{mode}' | Generating {MAX_NEW_TOKENS} tokens...")
        messages = [{"role": "user", "content": cfg["text"]}]
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(DEVICE)
        in_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                min_new_tokens=MAX_NEW_TOKENS,
                output_hidden_states=True,
                return_dict_in_generate=True,
                pad_token_id=tokenizer.eos_token_id,
                **cfg["params"]
            )

        gen_ids = out.sequences[0, in_len:].cpu().tolist()
        tokens = [tokenizer.decode([tid]) for tid in gen_ids]
        sample_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)[:140].replace("\n", " ")
        print(f"[TEXT] {sample_txt}...")

        meta["modes"][mode] = {"tokens": tokens, "sample": sample_txt, "pca_var": {}}

        for L in SCAN_LAYERS:
            H = np.stack([out.hidden_states[s][L][0, -1, :].float().cpu().numpy() for s in range(len(out.hidden_states))], axis=0)
            if mode == "normal" and L == 27:
                ref_H_L27 = H.copy()
            D_cos = cosine_distance_matrix(H)
            pca = PCA(n_components=3, random_state=42)
            xyz = pca.fit_transform(H).astype(np.float32)
            var3 = float(np.sum(pca.explained_variance_ratio_))
            meta["modes"][mode]["pca_var"][str(L)] = round(var3, 4)
            arrays[f"{mode}_L{L}_dist"] = D_cos
            arrays[f"{mode}_L{L}_xyz"] = xyz

        print(f"  -> 3D PCA Var: L00={meta['modes'][mode]['pca_var']['0']*100:.1f}%, "
              f"L15={meta['modes'][mode]['pca_var']['15']*100:.1f}%, "
              f"L27={meta['modes'][mode]['pca_var']['27']*100:.1f}%, "
              f"L36={meta['modes'][mode]['pca_var']['36']*100:.1f}%")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Генерируем нулевую модель (Random Walk на гиперсфере S^2047)
    print("\n[NULL] Generating calibrated spherical random walk...")
    H_null = generate_null_walk(ref_H_L27)
    D_null = cosine_distance_matrix(H_null)
    pca_null = PCA(n_components=3, random_state=42)
    xyz_null = pca_null.fit_transform(H_null).astype(np.float32)
    var_null = float(np.sum(pca_null.explained_variance_ratio_))
    meta["modes"]["null_walk"] = {"tokens": [f"rw_{i}" for i in range(MAX_NEW_TOKENS)], "sample": "Spherical Random Walk", "pca_var": {"27": round(var_null, 4)}}
    for L in SCAN_LAYERS:
        arrays[f"null_walk_L{L}_dist"] = D_null
        arrays[f"null_walk_L{L}_xyz"] = xyz_null
    print(f"  -> Null Walk 3D PCA Var={var_null*100:.1f}%, D_cos max={D_null.max():.3f}")

    np.savez_compressed("deep_scan_data.npz", **arrays)
    with open("deep_scan_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n[DONE] Saved 'deep_scan_data.npz' and 'deep_scan_meta.json'.")

if __name__ == "__main__":
    main()
