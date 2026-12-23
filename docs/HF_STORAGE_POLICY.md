# Hugging Face Private Storage Guardrails (Phase 4 CMIX)

These rules are mandatory for every Phase 4 encode/decode/diagnostic action using `adamwarlockseen-sys/cmix-test` and Hugging Face (`Utkarsh-X`).

## 1. Two-Repo Private Layout (Never Mix Prep & Checkpoints)
- **Static prep repo (private):** `Utkarsh-X/cmix-prep-static` (~1.01 GB)
  - Holds ONLY `phase4/prep/*` (`comp9_clean`, `comp9_ckpt`, `cmix_orig_clean`, `cmix_orig_ckpt`, `cmix_ckpt.map`, `enwik9`, `prep_manifest.json`, and `.dict` when persisted).
  - Never upload run checkpoints, partial streams, or diagnostic blobs here.
- **Disposable scratch repo (private):** `Utkarsh-X/cmix-run-scratch`
  - Holds ONLY active run checkpoints (`phase4/enc_run_<id>/hop_<k>/...` or `phase4/dec_run_<id>/hop_<k>/...`).
  - Safe to compact-reset (`delete_repo` + `create_repo` with `private=True`) without affecting `Utkarsh-X/cmix-prep-static`.
- **Never** use public HF repos for CI scratch churn. Never touch `Utkarsh-X/cmix` or `CMX_CHECKPOINT=0`.

## 2. Rolling Retention Policy (Keep 2–3 Verified Hops Only)
- **During an active run:** Retain only the **latest 3 verified hops** (`hop_k`, `hop_{k-1}`, `hop_{k-2}`).
- **Verification definition:** A hop is verified only when `hop_summary.json` AND (`checkpoint.bin.zst` + `checkpoint_manifest.json` OR `archive9`) are uploaded.
- **Pruning trigger:** Delete `hop_{k-3}` (and older) **only after** `hop_k` has uploaded and passed verification. Never delete `hop_k` until `hop_{k+1}` is uploaded and verified.
- **When starting a new run or diagnostic build:** Remove obsolete `enc_run_*` / `dec_run_*` folders so dead runs never accumulate.

## 3. Pre-Flight Storage Guardrail (Mandatory Before Every 2h+ Hop)
Run `scripts/hf_storage_guard.py` before launching `comp9` / `archive9`:
- **`< 40 GB`** (`scratch` and account private total): **OK** — proceed.
- **`40–60 GB`**: **WARN** — proceed and schedule a compact reset at the end of the batch.
- **`> 60 GB` or `< 14 GB` headroom under 100 GB**: **HARD STOP / AUTO COMPACT RESET**:
  1. Download the latest 2 verified hops (always including `resume_prefix`) to `/mnt/work/hf_compact`.
  2. Verify every file is non-empty and matches recorded SHA-256 checksums (`hop_summary.json`).
  3. Call `delete_repo("Utkarsh-X/cmix-run-scratch", repo_type="dataset")` then `create_repo("Utkarsh-X/cmix-run-scratch", repo_type="dataset", private=True)`.
  4. Re-upload **only** those verified hops.
  5. Re-query `usedStorage` and confirm `< 60 GB` (with `>= 14 GB` headroom).
- **If compact reset fails:** Abort immediately. Never start a 2-hour hop without confirmed headroom.

## 4. Security & Traceability
- Credentials stay strictly in GitHub Secrets (`HF_TOKEN`) and `/root/.config/cmix_runner/`. Never print or commit tokens.
- Log the quota report JSON (`[HF_GUARD QUOTA]`) in every hop log for auditability.
