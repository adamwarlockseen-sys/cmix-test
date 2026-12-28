#!/usr/bin/env python3
"""Hugging Face private storage guardrail for Phase 4 CMIX runs.

Enforces:
- Two-repo split (both private):
    prep repo:    Utkarsh-X/cmix-prep-static  (~1.01 GB static artifacts)
    scratch repo: Utkarsh-X/cmix-run-scratch  (active run hops only)
- Pre-flight quota check before every 2-hour hop:
    < 40 GB:   OK
    40-60 GB:  WARN (schedule compact reset at end of batch)
    > 60 GB:   Auto safe compact_reset(keep=2); abort if reset fails
- Post-upload rolling retention:
    Keep only the latest 3 verified hops (hop_k, hop_{k-1}, hop_{k-2})
    and prune obsolete enc_run_* / dec_run_* folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

DEFAULT_PREP_REPO = "Utkarsh-X/cmix-prep-static"
DEFAULT_SCRATCH_REPO = "Utkarsh-X/cmix-run-scratch"
DEFAULT_OWNER = "Utkarsh-X"
WARN_GB = 40.0
HARD_GB = 60.0
MIN_HEADROOM_GB = 14.0  # >= 2x typical ~7 GB checkpoint
ACCOUNT_LIMIT_GB = 100.0
ACCOUNT_HARD_GB = 85.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def retry_call(fn, label: str, attempts: int = 3):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            print(f"[HF_GUARD RETRY {i}/{attempts}] {label} failed: {exc}", flush=True)
            if i == attempts:
                raise
            time.sleep(5 * (2 ** (i - 1)))


def _extract_used_storage(obj) -> int:
    val = getattr(obj, "used_storage", None)
    if val is None:
        val = getattr(obj, "usedStorage", None)
    return int(val or 0)


def repo_used_bytes(api: HfApi, repo_id: str) -> int:
    try:
        info = api.dataset_info(repo_id=repo_id, expand=["usedStorage"])
        return _extract_used_storage(info)
    except Exception as exc:
        print(f"[HF_GUARD WARN] repo_used_bytes({repo_id}) failed: {exc}", flush=True)
        return 0


def account_private_bytes(api: HfApi, owner: str) -> int:
    total = 0
    for ds in api.list_datasets(author=owner):
        try:
            di = api.dataset_info(repo_id=ds.id, expand=["private", "usedStorage"])
            if getattr(di, "private", False):
                total += _extract_used_storage(di)
        except Exception as exc:
            print(f"[HF_GUARD WARN] dataset_info({ds.id}) failed: {exc}", flush=True)
    for m in api.list_models(author=owner):
        try:
            mi = api.model_info(repo_id=m.id, expand=["private", "usedStorage"])
            if getattr(mi, "private", False):
                total += _extract_used_storage(mi)
        except Exception as exc:
            print(f"[HF_GUARD WARN] model_info({m.id}) failed: {exc}", flush=True)
    return total


def check_quota(
    api: HfApi,
    prep_repo: str = DEFAULT_PREP_REPO,
    scratch_repo: str = DEFAULT_SCRATCH_REPO,
    owner: str = DEFAULT_OWNER,
    warn_gb: float = WARN_GB,
    hard_gb: float = HARD_GB,
    account_hard_gb: float = ACCOUNT_HARD_GB,
    repo_only_hard_gb: bool = False,
) -> dict:
    prep_b = repo_used_bytes(api, prep_repo)
    scratch_b = repo_used_bytes(api, scratch_repo)
    acct_b = account_private_bytes(api, owner)

    prep_gb = prep_b / 1e9
    scratch_gb = scratch_b / 1e9
    acct_gb = acct_b / 1e9
    headroom_gb = max(0.0, ACCOUNT_LIMIT_GB - acct_gb)

    if acct_gb > account_hard_gb or headroom_gb < MIN_HEADROOM_GB:
        status = "ACCOUNT_ABORT"
    elif scratch_gb > hard_gb or (not repo_only_hard_gb and acct_gb > hard_gb):
        status = "HARD_RESET_REQUIRED"
    elif scratch_gb >= warn_gb or (not repo_only_hard_gb and acct_gb >= warn_gb):
        status = "WARN"
    else:
        status = "OK"

    report = {
        "prep_repo": prep_repo,
        "prep_gb": round(prep_gb, 3),
        "scratch_repo": scratch_repo,
        "scratch_gb": round(scratch_gb, 3),
        "account_private_gb": round(acct_gb, 3),
        "headroom_gb": round(headroom_gb, 3),
        "warn_gb": warn_gb,
        "hard_gb": hard_gb,
        "account_hard_gb": account_hard_gb,
        "repo_only_hard_gb": repo_only_hard_gb,
        "status": status,
    }
    print(f"[HF_GUARD QUOTA] {json.dumps(report)}", flush=True)
    return report


def _hop_num(hop_dir: str) -> int:
    m = re.search(r"/hop_(\d+)$", hop_dir)
    return int(m.group(1)) if m else -1


def _run_prefix_of(prefix: str) -> str:
    """Return 'phase4/enc_run_12345' from 'phase4/enc_run_12345/hop_2' or itself."""
    return re.sub(r"/hop_\d+$", "", prefix.rstrip("/"))


def list_repo_tree(api: HfApi, scratch_repo: str) -> list[str]:
    try:
        return list(api.list_repo_files(repo_id=scratch_repo, repo_type="dataset"))
    except Exception:
        return []


def list_verified_hops(api: HfApi, scratch_repo: str, run_prefix: str) -> list[str]:
    """Return verified hop prefixes sorted oldest -> newest."""
    rp = _run_prefix_of(run_prefix)
    files = list_repo_tree(api, scratch_repo)
    by_hop: dict[str, set[str]] = {}
    for f in files:
        if not f.startswith(rp + "/hop_"):
            continue
        parts = f.split("/")
        if len(parts) < 4:
            continue
        hop_prefix = "/".join(parts[:3])
        by_hop.setdefault(hop_prefix, set()).add(parts[-1])

    verified = []
    for hop_prefix, names in by_hop.items():
        # A hop is verified if it has hop_summary.json AND either a checkpoint pair or archive9.
        has_ckpt = {"checkpoint.bin.zst", "checkpoint_manifest.json"}.issubset(names)
        has_final = "archive9" in names
        if "hop_summary.json" in names and (has_ckpt or has_final):
            verified.append(hop_prefix)

    verified.sort(key=_hop_num)
    return verified


def _delete_paths(api: HfApi, repo_id: str, paths: list[str], reason: str):
    if not paths:
        return
    print(f"[HF_GUARD PRUNE] deleting {len(paths)} files ({reason})", flush=True)
    # Chunk deletes so commits stay manageable
    chunk_size = 50
    for i in range(0, len(paths), chunk_size):
        chunk = paths[i : i + chunk_size]
        from huggingface_hub import CommitOperationDelete

        ops = [CommitOperationDelete(path_in_repo=p) for p in chunk]
        retry_call(
            lambda o=ops: api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=o,
                commit_message=reason,
            ),
            f"delete commit ({len(chunk)} files)",
        )


def prune_old_hops(
    api: HfApi,
    scratch_repo: str = DEFAULT_SCRATCH_REPO,
    active_run_prefix: str = "",
    keep: int = 3,
    prune_other_runs: bool = True,
    allow_keep_one: bool = False,
) -> dict:
    """Retain only the latest `keep` verified hops of active_run_prefix.

    Optionally removes obsolete enc_run_* / dec_run_* folders from other runs.
    Never deletes the latest verified hop(s).
    """
    keep = max(1 if allow_keep_one else 2, keep)
    files = list_repo_tree(api, scratch_repo)
    if not files:
        return {"deleted_files": 0, "kept_hops": []}

    active_rp = _run_prefix_of(active_run_prefix) if active_run_prefix else ""
    to_delete: list[str] = []
    kept_hops: list[str] = []

    if active_rp:
        verified = list_verified_hops(api, scratch_repo, active_rp)
        kept_hops = verified[-keep:] if verified else []
        old_hops = verified[:-keep] if len(verified) > keep else []
        for oh in old_hops:
            for f in files:
                if f.startswith(oh + "/"):
                    to_delete.append(f)

        if prune_other_runs:
            for f in files:
                if not f.startswith("phase4/"):
                    continue
                if f.startswith(active_rp + "/"):
                    continue
                if re.match(r"^phase4/(enc_run_|dec_run_)", f):
                    to_delete.append(f)

    to_delete = sorted(set(to_delete))
    if to_delete:
        _delete_paths(
            api,
            scratch_repo,
            to_delete,
            f"Prune obsolete hops (keep latest {keep} of {active_rp})",
        )
    else:
        print(f"[HF_GUARD PRUNE] nothing to prune (kept={kept_hops})", flush=True)
    return {"deleted_files": len(to_delete), "kept_hops": kept_hops}


def compact_reset(
    api: HfApi,
    scratch_repo: str = DEFAULT_SCRATCH_REPO,
    active_run_prefix: str = "",
    resume_prefix: str = "",
    keep: int = 2,
    work_dir: Path = Path("/mnt/work/hf_compact"),
    prep_repo: str = DEFAULT_PREP_REPO,
    owner: str = DEFAULT_OWNER,
    allow_keep_one: bool = False,
) -> dict:
    """Safely reset scratch repo to reclaim Xet/LFS history bloat.

    1. Determine latest `keep` verified hops (always including resume_prefix).
    2. Download every file in those hops to work_dir and verify non-empty + SHA-256.
    3. delete_repo(scratch_repo) -> create_repo(scratch_repo, private=True).
    4. Re-upload ONLY those verified hops.
    5. Verify usedStorage dropped below HARD_GB.
    """
    keep = max(1 if allow_keep_one else 2, keep)
    all_files = list_repo_tree(api, scratch_repo)
    keep_prefixes: list[str] = []

    if active_run_prefix:
        verified = list_verified_hops(api, scratch_repo, active_run_prefix)
        keep_prefixes.extend(verified[-keep:])

    if resume_prefix:
        rp = resume_prefix.rstrip("/")
        if rp not in keep_prefixes:
            keep_prefixes.append(rp)
            # Also try to include the immediately preceding hop if present
            parent_rp = _run_prefix_of(rp)
            res_verified = list_verified_hops(api, scratch_repo, parent_rp)
            for h in res_verified[-keep:]:
                if h not in keep_prefixes:
                    keep_prefixes.append(h)

    keep_prefixes = sorted(set(keep_prefixes), key=lambda p: (_run_prefix_of(p), _hop_num(p)))
    # Trim strictly to the newest `keep` if we gathered extras, while always keeping resume_prefix
    if len(keep_prefixes) > keep:
        pinned = resume_prefix.rstrip("/") if resume_prefix else ""
        tail = keep_prefixes[-keep:]
        if pinned and pinned not in tail:
            tail = [pinned, *keep_prefixes[-(keep - 1) :]]
        keep_prefixes = tail

    keep_files = sorted(
        f for f in all_files if any(f.startswith(kp + "/") for kp in keep_prefixes)
    )
    print(
        f"[HF_GUARD COMPACT] keeping {len(keep_prefixes)} hop(s) ({len(keep_files)} files): {keep_prefixes}",
        flush=True,
    )

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download and verify locally before deleting anything remotely
    downloaded: list[tuple[str, Path, int, str]] = []
    for repo_path in keep_files:
        local_dest = work_dir / repo_path
        local_dest.parent.mkdir(parents=True, exist_ok=True)

        def _dl(rp=repo_path, dest=local_dest):
            p = hf_hub_download(
                repo_id=scratch_repo,
                repo_type="dataset",
                filename=rp,
                local_dir=str(work_dir / "_dl_tmp"),
            )
            os.replace(p, dest)

        retry_call(_dl, f"compact download {repo_path}")
        sz = local_dest.stat().st_size
        if sz == 0:
            raise RuntimeError(f"Compact reset aborted: downloaded 0-byte file {repo_path}")
        digest = sha256_file(local_dest)
        downloaded.append((repo_path, local_dest, sz, digest))
        print(f"[HF_GUARD COMPACT] verified local {repo_path} ({sz} B, sha256={digest[:16]}...)", flush=True)

    # Verify hop_summary.json hashes where present
    for kp in keep_prefixes:
        sum_p = work_dir / kp / "hop_summary.json"
        if sum_p.exists():
            data = json.loads(sum_p.read_text())
            ckpt_p = work_dir / kp / "checkpoint.bin.zst"
            if ckpt_p.exists() and "checkpoint_sha256" in data:
                actual = sha256_file(ckpt_p)
                if actual != data["checkpoint_sha256"]:
                    raise RuntimeError(
                        f"Compact reset aborted: SHA-256 mismatch for {kp}/checkpoint.bin.zst "
                        f"got {actual} expected {data['checkpoint_sha256']}"
                    )
            pname = data.get("partial_name", "")
            if pname and (work_dir / kp / pname).exists() and "partial_sha256" in data:
                actual = sha256_file(work_dir / kp / pname)
                if actual != data["partial_sha256"]:
                    raise RuntimeError(
                        f"Compact reset aborted: SHA-256 mismatch for {kp}/{pname} "
                        f"got {actual} expected {data['partial_sha256']}"
                    )

    # 2. Delete and recreate scratch repo (private)
    print(f"[HF_GUARD COMPACT] deleting & recreating private repo {scratch_repo}", flush=True)
    retry_call(
        lambda: api.delete_repo(repo_id=scratch_repo, repo_type="dataset", missing_ok=True),
        f"delete_repo {scratch_repo}",
    )
    time.sleep(3)
    retry_call(
        lambda: api.create_repo(repo_id=scratch_repo, repo_type="dataset", private=True, exist_ok=True),
        f"create_repo {scratch_repo}",
    )

    # 3. Re-upload ONLY verified files
    for repo_path, local_dest, sz, digest in downloaded:
        retry_call(
            lambda ld=local_dest, rp=repo_path: api.upload_file(
                path_or_fileobj=str(ld),
                path_in_repo=rp,
                repo_id=scratch_repo,
                repo_type="dataset",
            ),
            f"compact re-upload {repo_path}",
        )
        print(f"[HF_GUARD COMPACT] re-uploaded {repo_path} ({sz} B)", flush=True)

    # 4. Cleanup local staging dir
    shutil.rmtree(work_dir, ignore_errors=True)

    # 5. Confirm headroom restored
    time.sleep(2)
    after = check_quota(api, prep_repo=prep_repo, scratch_repo=scratch_repo, owner=owner)
    if after["status"] == "HARD_RESET_REQUIRED":
        raise RuntimeError(
            f"Compact reset completed but quota still unsafe: {json.dumps(after)}"
        )
    return {"kept_hops": keep_prefixes, "reuploaded_files": len(downloaded), "after": after}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["check", "preflight", "prune", "compact-reset"],
        required=True,
    )
    ap.add_argument("--prep-repo", default=DEFAULT_PREP_REPO)
    ap.add_argument("--scratch-repo", default=DEFAULT_SCRATCH_REPO)
    ap.add_argument("--owner", default=DEFAULT_OWNER)
    ap.add_argument("--active-run-prefix", default="")
    ap.add_argument("--resume-prefix", default="")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--warn-gb", type=float, default=WARN_GB)
    ap.add_argument("--hard-gb", type=float, default=HARD_GB)
    ap.add_argument("--account-hard-gb", type=float, default=ACCOUNT_HARD_GB)
    ap.add_argument("--repo-only-hard-gb", action="store_true")
    ap.add_argument("--allow-keep-one", action="store_true")
    ap.add_argument("--no-prune-other-runs", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required")
    api = HfApi(token=token)

    if args.mode == "check":
        q = check_quota(
            api,
            args.prep_repo,
            args.scratch_repo,
            args.owner,
            args.warn_gb,
            args.hard_gb,
            args.account_hard_gb,
            args.repo_only_hard_gb,
        )
        print(json.dumps(q, indent=2), flush=True)
    elif args.mode == "preflight":
        q = check_quota(
            api,
            args.prep_repo,
            args.scratch_repo,
            args.owner,
            args.warn_gb,
            args.hard_gb,
            args.account_hard_gb,
            args.repo_only_hard_gb,
        )
        if q["status"] == "OK":
            return
        if q["status"] == "WARN":
            print(
                f"[HF_GUARD WARN] storage at scratch={q['scratch_gb']}GB acct={q['account_private_gb']}GB "
                "— schedule compact reset at end of batch",
                flush=True,
            )
            return
        if q["status"] == "ACCOUNT_ABORT":
            raise SystemExit(
                f"[HF_GUARD ABORT] account private storage unsafe ({q['account_private_gb']}GB > "
                f"{q['account_hard_gb']}GB or headroom {q['headroom_gb']}GB < {MIN_HEADROOM_GB}GB); "
                "aborting without deleting any repo to avoid cross-chain reset races"
            )
        target_keep = 1 if (args.allow_keep_one and args.keep <= 1) else min(args.keep, 2)
        print(f"[HF_GUARD] HARD_RESET_REQUIRED -> running safe compact_reset(keep={target_keep})", flush=True)
        res = compact_reset(
            api,
            scratch_repo=args.scratch_repo,
            active_run_prefix=args.active_run_prefix,
            resume_prefix=args.resume_prefix,
            keep=target_keep,
            prep_repo=args.prep_repo,
            owner=args.owner,
            allow_keep_one=args.allow_keep_one,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.mode == "prune":
        res = prune_old_hops(
            api,
            scratch_repo=args.scratch_repo,
            active_run_prefix=args.active_run_prefix,
            keep=args.keep,
            prune_other_runs=not args.no_prune_other_runs,
            allow_keep_one=args.allow_keep_one,
        )
        print(json.dumps(res, indent=2), flush=True)
    elif args.mode == "compact-reset":
        target_keep = 1 if (args.allow_keep_one and args.keep <= 1) else min(args.keep, 2)
        res = compact_reset(
            api,
            scratch_repo=args.scratch_repo,
            active_run_prefix=args.active_run_prefix,
            resume_prefix=args.resume_prefix,
            keep=target_keep,
            prep_repo=args.prep_repo,
            owner=args.owner,
            allow_keep_one=args.allow_keep_one,
        )
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
