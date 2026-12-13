import time
import json
import torch
import numpy as np
from ripser import ripser
from transformers import AutoTokenizer, AutoModelForCausalLM, RepetitionPenaltyLogitsProcessor

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MONITOR_LAYER = 27
WINDOW = 75
CHECK_EVERY = 4
MAX_TOKENS = 280

PROMPT = (
    "Derive the complete mathematical proof of the Picard-Lindelof theorem for the existence "
    "and uniqueness of solutions to ordinary differential equations using Banach fixed-point theorem, "
    "detailing every step of the contraction mapping."
)

def cosine_dist(X: np.ndarray) -> np.ndarray:
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    D = 1.0 - np.clip(U @ U.T, -1.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D

def measure_window_tda(H_win: np.ndarray):
    D = cosine_dist(H_win)
    dgm1 = ripser(D, maxdim=1, distance_matrix=True)["dgms"][1]
    if len(dgm1) == 0:
        return 0.0, 0.0
    lt = dgm1[:, 1] - dgm1[:, 0]
    return float(np.max(lt)), float(np.sum(lt))

def main():
    print(f"[INIT] Loading {MODEL_ID} for Closed-Loop TDA Circuit Breaker...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
        use_kernels=False,
        local_files_only=True
    )
    model.eval()

    messages = [{"role": "user", "content": PROMPT}]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(DEVICE)

    # Стартуем в аварийном режиме (rep_penalty=0.78), который ранее вызывал срыв
    cur_rep_penalty = 0.78
    cur_temp = 0.45
    top_p = 0.92

    h_buffer = []
    base_max_h1, base_bca1 = [], []
    mu_h1, mu_bca1 = None, None
    triggered_at = -1
    shock_remaining = 0
    telemetry = []

    torch.manual_seed(42)
    past_key_values = None
    next_input = input_ids
    t0_total = time.perf_counter()

    with torch.no_grad():
        for step in range(1, MAX_TOKENS + 1):
            out = model(
                input_ids=next_input,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True
            )
            past_key_values = out.past_key_values
            h_vec = out.hidden_states[MONITOR_LAYER][0, -1, :].float().cpu().numpy()
            h_buffer.append(h_vec)

            logits = out.logits[:, -1, :].clone()
            rep_proc = RepetitionPenaltyLogitsProcessor(penalty=cur_rep_penalty)
            logits = rep_proc(input_ids, logits) / max(cur_temp, 1e-5)

            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cum_probs - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            next_tok = sorted_indices.gather(-1, torch.multinomial(sorted_probs, num_samples=1))

            input_ids = torch.cat([input_ids, next_tok], dim=-1)
            next_input = next_tok

            # Управление фазой импульса расцепления
            if shock_remaining > 0:
                shock_remaining -= 1
                if shock_remaining == 0:
                    cur_rep_penalty = 1.12
                    cur_temp = 0.50
                    print(f"[STEERING t={step:03d}] Shock complete -> relaxed to stable cruise (rep=1.12, T=0.50)")

            # Топологический мониторинг каждые CHECK_EVERY шагов
            if step >= WINDOW and step % CHECK_EVERY == 0:
                t_rip0 = time.perf_counter()
                max_h1, bca1 = measure_window_tda(np.stack(h_buffer[-WINDOW:], axis=0))
                rip_ms = (time.perf_counter() - t_rip0) * 1000.0

                if step <= 100:
                    base_max_h1.append(max_h1)
                    base_bca1.append(bca1)
                    mu_h1 = float(np.mean(base_max_h1))
                    mu_bca1 = float(np.mean(base_bca1))
                elif triggered_at == -1:
                    h1_ratio = max_h1 / max(mu_h1, 1e-6)
                    bca_ratio = bca1 / max(mu_bca1, 1e-6)
                    if h1_ratio > 1.40 or bca_ratio < 0.60:
                        triggered_at = step
                        shock_remaining = 25
                        cur_rep_penalty = 1.38
                        cur_temp = 0.85
                        print(f"\n[CIRCUIT BREAKER TRIGGERED at t={step:03d}] "
                              f"MaxH1={max_h1:.4f} ({h1_ratio:.2f}x), BCA1={bca1:.3f} ({bca_ratio:.2f}x) "
                              f"[ripser={rip_ms:.1f}ms] -> Injecting 25-tok Recovery Pulse (rep=1.38, T=0.85)!\n")

                telemetry.append({
                    "t": step, "max_H1": round(max_h1, 4), "BCA1": round(bca1, 4),
                    "rep_penalty": cur_rep_penalty, "ripser_ms": round(rip_ms, 2)
                })

    gen_tokens = input_ids[0, -MAX_TOKENS:].cpu().tolist()
    full_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    elapsed = time.perf_counter() - t0_total

    print(f"[DONE] Generated {MAX_TOKENS} tokens in {elapsed:.1f}s | Trigger step: {triggered_at}")
    print("\n--- RECOVERED TEXT TAIL (Last 450 chars) ---")
    print(full_text[-450:])

    with open("exp3_circuit_breaker.json", "w", encoding="utf-8") as f:
        json.dump({"triggered_at": triggered_at, "telemetry": telemetry, "text": full_text}, f, indent=2)

if __name__ == "__main__":
    main()
