# Tiered Edge-to-1M Serving Cascade (`lab-feet`)

`src/lab_feet/tiered_serving.py` connects `lab-feet`'s sub-millisecond `L0` `W4A8` integer reflex runtime to single-GPU `1,048,576`-token (`1M`) `3:1` hybrid recurrent serving (`Qwen4-35B-A3B` & `MiniMax-M4` co-design) and verifier-guided `Try-Again@5` frontier escalation.

## Architecture Overview

```mermaid
flowchart LR
    Req["Sensor + Protocol Context Request"] --> T0["Tier 0: L0 W4A8 Reflex (<1 ms, 0 GPU VRAM)"]
    T0 -- "Conf >= q_(1-alpha) & Formal OK" --> Out0["Certified Edge Action"]
    T0 -- "OOD / Symbolic / Bounds Escalation" --> T1["Tier 1: Single-GPU 3.8B-Active 3:1 DeltaNet + INT4 KV + MFlashKV"]
    T1 -- "Uncertainty <= tau_1 & Verifier OK" --> Out1["Fast Hybrid Action"]
    T1 -- "Reuse S_t & INT4 KV Prefix (0 Reprefill)" --> T2["Tier 2: Try-Again@5 + Tabu Repair"]
    T2 -- "Verified" --> Out2["Repaired Certified Action"]
    T2 -- "Unverified after K=5" --> Hold["Fail-Closed SAFE_HOLD (Reward = 0.0)"]
```

## Key Guarantees

1. **Strict Single-GPU VRAM Cap (`24 GiB` / `48 GiB`) up to `1,048,576` Tokens**:
   - `48` Gated-DeltaNet layers maintain a fixed $O(1)$ recurrent state (`48.0 MiB` total regardless of sequence length).
   - `16` QSA sparse-attention layers store `pack_4bit` `INT4` KV pages (`8.125 GiB` across `1M` tokens vs `264.0 GiB` dense BF16 KV — **`32.3x` KV reduction**).
   - `MFlashKVPageBudgetManager` evicts cold `INT4` pages to pinned host RAM and prefetches lookahead landmark pages so GPU VRAM stays strictly below `24.0 GiB` (`23.67 GiB` peak at `1M` tokens) or holds `100%` of pages resident on a `48.0 GiB` GPU.
2. **State-Preserving Escalation (`reprefill_tokens = 0`)**:
   - Escalating from Tier 1 to Tier 2 snapshots and reuses the recurrent Gated-DeltaNet state $S_t$ and `INT4` KV prefix without re-prefilling context tokens.
3. **Multiplicative Anti-Reward-Hacking Gate & Fail-Closed Safety**:
   - Any unverified hypothesis receives `compute_aware_reward = 0.0` and transitions to `SAFE_HOLD` if `Try-Again@5` exhausts its repair budget.

## CLI Usage

```bash
python -m lab_feet.tiered_serving --vram-cap-gib 24 --json-out reports/tiered_1m_cascade.json
```
