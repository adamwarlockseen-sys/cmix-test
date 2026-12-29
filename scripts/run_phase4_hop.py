#!/usr/bin/env python3
"""Bounded Phase 4 full-enwik9 (-e / archive9) checkpoint/restore hop runner.

Uses the two-repo private Hugging Face layout:
- prep repo (static, ~1 GB):     Utkarsh-X/cmix-prep-static
- scratch repo (rolling hops):   Utkarsh-X/cmix-run-scratch
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

import hf_storage_guard as guard

ENWIK9_SHA256 = "159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc"
ENWIK9_BYTES = 1000000000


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
            print(f"[RETRY {i}/{attempts}] {label} failed: {exc}", flush=True)
            if i == attempts:
                raise
            time.sleep(5 * (2 ** (i - 1)))


def hf_download(api: HfApi, repo_id: str, repo_path: str, local_path: Path):
    local_path.parent.mkdir(parents=True, exist_ok=True)

    def _dl():
        downloaded = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=repo_path,
            local_dir=str(local_path.parent / "_hf_dl"),
        )
        src = Path(downloaded)
        if local_path.exists():
            local_path.unlink()
        os.replace(src, local_path)

    retry_call(_dl, f"download {repo_id}:{repo_path}")


def hf_upload(api: HfApi, repo_id: str, local_path: Path, repo_path: str):
    def _up():
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="dataset",
        )

    retry_call(_up, f"upload {repo_id}:{repo_path}")


def run_monitored(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path, partial_path: Path):
    time_out = cwd / "usr_bin_time.txt"
    full_cmd = ["/usr/bin/time", "-v", "-o", str(time_out), *cmd]
    t0 = time.monotonic()
    last_print = t0
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            full_cmd, cwd=str(cwd), env=env, stdout=logf, stderr=subprocess.STDOUT
        )
        peak_rss_kib = 0
        peak_swap_kib = 0
        while True:
            ret = proc.poll()
            status_p = Path(f"/proc/{proc.pid}/status")
            cur_rss = 0
            if status_p.exists():
                try:
                    txt = status_p.read_text()
                    for line in txt.splitlines():
                        if line.startswith("VmRSS:"):
                            cur_rss = int(line.split()[1])
                            peak_rss_kib = max(peak_rss_kib, cur_rss)
                        elif line.startswith("VmSwap:"):
                            peak_swap_kib = max(peak_swap_kib, int(line.split()[1]))
                except OSError:
                    pass
            now = time.monotonic()
            if now - last_print >= 300.0:
                psz = partial_path.stat().st_size if partial_path.exists() else 0
                print(
                    f"[PROGRESS] elapsed={now - t0:.0f}s cur_rss={cur_rss/1024:.1f}MiB "
                    f"peak_rss={peak_rss_kib/1024:.1f}MiB partial={psz}B",
                    flush=True,
                )
                last_print = now
            if ret is not None:
                break
            time.sleep(2.0)
    wall_s = time.monotonic() - t0
    if ret != 0:
        if log_path.exists():
            _lt = log_path.read_text(errors="replace")
            _ckpt_lines = [l for l in _lt.splitlines() if "[CMX_CKPT]" in l]
            if _ckpt_lines:
                print("=== ALL [CMX_CKPT] LINES ===", flush=True)
                print("\n".join(_ckpt_lines[:400]), flush=True)
                print("=== END [CMX_CKPT] LINES ===", flush=True)
            print(_lt if len(_lt) <= 12000 else (_lt[:4000] + "\n...[TRUNC]...\n" + _lt[-8000:]), flush=True)
        subprocess.run(["ls", "-la", str(cwd)], check=False)
        if ret < 0 or ret >= 128:
            gdb_cmd = ["gdb", "-batch", "-ex", f"run {' '.join(cmd[1:])}", "-ex", "bt", "-ex", "info registers", str(cmd[0])]
            subprocess.run(gdb_cmd, cwd=str(cwd), env=env, check=False)
        raise SystemExit(f"Command failed with exit code {ret}: {' '.join(cmd)}")
    ubt = time_out.read_text() if time_out.exists() else ""
    for line in ubt.splitlines():
        if "Maximum resident set size (kbytes):" in line:
            peak_rss_kib = max(peak_rss_kib, int(line.split(":")[-1].strip()))
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_kib": peak_rss_kib,
        "peak_swap_kib": peak_swap_kib,
        "usr_bin_time": ubt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["encode", "decode"], required=True)
    ap.add_argument("--hf-repo", default="", help="Deprecated alias for --scratch-repo")
    ap.add_argument("--prep-repo", default=guard.DEFAULT_PREP_REPO)
    ap.add_argument("--scratch-repo", default=guard.DEFAULT_SCRATCH_REPO)
    ap.add_argument("--prep-prefix", default="phase4/prep")
    ap.add_argument("--archive-repo-path", default="")
    ap.add_argument("--resume-prefix", default="")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--wall-limit-s", type=int, default=16200)
    ap.add_argument("--keep-hops", type=int, default=3)
    ap.add_argument("--bin-name", default="comp9_ckpt")
    ap.add_argument("--enwik9-repo", default="")
    ap.add_argument("--warn-gb", type=float, default=guard.WARN_GB)
    ap.add_argument("--hard-gb", type=float, default=guard.HARD_GB)
    ap.add_argument("--account-hard-gb", type=float, default=guard.ACCOUNT_HARD_GB)
    ap.add_argument("--repo-only-hard-gb", action="store_true")
    ap.add_argument("--allow-keep-one", action="store_true")
    ap.add_argument("--no-prune-other-runs", action="store_true")
    ap.add_argument("--work-dir", default="/mnt/work/run")
    args = ap.parse_args()

    prep_repo = args.prep_repo
    scratch_repo = args.scratch_repo or args.hf_repo or guard.DEFAULT_SCRATCH_REPO

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required")
    api = HfApi(token=token)

    # Mandatory pre-flight HF storage guardrail BEFORE starting any 2h+ hop.
    q = guard.check_quota(
        api,
        prep_repo=prep_repo,
        scratch_repo=scratch_repo,
        warn_gb=args.warn_gb,
        hard_gb=args.hard_gb,
        account_hard_gb=args.account_hard_gb,
        repo_only_hard_gb=args.repo_only_hard_gb,
    )
    if q["status"] == "ACCOUNT_ABORT":
        raise SystemExit(
            f"[PHASE4 ABORT] account private storage unsafe ({q['account_private_gb']}GB > "
            f"{q['account_hard_gb']}GB or headroom {q['headroom_gb']}GB < {guard.MIN_HEADROOM_GB}GB); "
            "aborting without deleting any repo"
        )
    if q["status"] == "HARD_RESET_REQUIRED":
        reset_keep = 1 if (args.allow_keep_one and args.keep_hops <= 1) else 2
        print(f"[PHASE4] Storage over hard limit — executing safe compact_reset(keep={reset_keep})", flush=True)
        guard.compact_reset(
            api,
            scratch_repo=scratch_repo,
            active_run_prefix=args.out_prefix,
            resume_prefix=args.resume_prefix,
            keep=reset_keep,
            prep_repo=prep_repo,
            allow_keep_one=args.allow_keep_one,
        )
    elif q["status"] == "WARN":
        print(f"[PHASE4 WARN] Storage in WARN band (scratch={q['scratch_gb']}GB acct={q['account_private_gb']}GB)", flush=True)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ckpt_in = work / "ckpt_in"
    ckpt_out = work / "ckpt_out"
    ckpt_in.mkdir(parents=True, exist_ok=True)
    ckpt_out.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if args.wall_limit_s > 0:
        env["CMX_CKPT_WALL_LIMIT_S"] = str(args.wall_limit_s)
    env["CMX_CKPT_OUT_DIR"] = str(ckpt_out)

    if args.mode == "encode":
        bin_path = work / args.bin_name
        in_path = work / "enwik9"
        partial_name = "payload.partial"
        partial_path = work / partial_name
        hf_download(api, prep_repo, f"{args.prep_prefix}/{args.bin_name}", bin_path)
        os.chmod(bin_path, 0o755)
        hf_download(api, args.enwik9_repo or prep_repo, f"{args.prep_prefix}/enwik9", in_path)
        cmd = [str(bin_path), "-e", "enwik9", partial_name]
    else:
        arch_path = work / "archive9"
        partial_name = ".cmix.temp"
        partial_path = work / partial_name
        arch_repo = args.archive_repo_path
        if not arch_repo:
            raise SystemExit("--archive-repo-path required for decode mode")
        arch_src_repo = prep_repo if arch_repo.startswith("phase4/final/") else scratch_repo
        print(f"[PHASE4] downloading decode archive {arch_repo} from {arch_src_repo}", flush=True)
        hf_download(api, arch_src_repo, arch_repo, arch_path)
        os.chmod(arch_path, 0o755)
        cmd = [str(arch_path)]

    if args.resume_prefix:
        hf_download(api, scratch_repo, f"{args.resume_prefix}/checkpoint.bin.zst", ckpt_in / "checkpoint.bin.zst")
        hf_download(api, scratch_repo, f"{args.resume_prefix}/checkpoint_manifest.json", ckpt_in / "checkpoint_manifest.json")
        hf_download(api, scratch_repo, f"{args.resume_prefix}/{partial_name}", partial_path)
        try:
            import shutil
            hf_download(api, scratch_repo, f"{args.resume_prefix}/dot_dict", work / "dot_dict_saved")
            shutil.copy2(work / "dot_dict_saved", work / ".dict")
            shutil.copy2(work / "dot_dict_saved", work / ".dict.ta")
            print("[PHASE4] restored dot_dict_saved -> .dict + .dict.ta", flush=True)
        except Exception:
            pass
        env["CMX_CKPT_RESUME_DIR"] = str(ckpt_in)

    # Keep .dict / .dict.ta present if self_extract_decomp() or text_start_pack removes them before CheckpointLoad()
    import shutil, threading
    _stop_dict = threading.Event()
    _saved_dict = work / "dot_dict_saved"
    def _dict_keeper():
        while not _stop_dict.is_set():
            if _saved_dict.exists():
                for _nm in (".dict", ".dict.ta"):
                    _dst = work / _nm
                    if not _dst.exists():
                        try:
                            shutil.copy2(_saved_dict, _dst)
                        except OSError:
                            pass
            time.sleep(0.05)
    _dt = None
    if args.mode == "decode" and _saved_dict.exists():
        _dt = threading.Thread(target=_dict_keeper, daemon=True)
        _dt.start()
    log_path = work / "hop.log"
    try:
        telemetry = run_monitored(cmd, work, env, log_path, partial_path)
    finally:
        _stop_dict.set()
        if _dt is not None:
            _dt.join(timeout=2.0)
    if log_path.exists():
        print(log_path.read_text(errors="replace"), flush=True)
    subprocess.run(["sync"], check=False)

    ckpt_file = ckpt_out / "checkpoint.bin.zst"
    man_file = ckpt_out / "checkpoint_manifest.json"
    summary = {
        "mode": args.mode,
        "prep_repo": prep_repo,
        "scratch_repo": scratch_repo,
        "wall_limit_s": args.wall_limit_s,
        "resume_prefix": args.resume_prefix,
        "out_prefix": args.out_prefix,
        "telemetry": telemetry,
    }

    if ckpt_file.exists() and man_file.exists():
        summary["completed"] = False
        summary["checkpoint_bytes"] = ckpt_file.stat().st_size
        summary["checkpoint_sha256"] = sha256_file(ckpt_file)
        summary["manifest"] = json.loads(man_file.read_text())
        summary["partial_name"] = partial_name
        summary["partial_bytes"] = partial_path.stat().st_size
        summary["partial_sha256"] = sha256_file(partial_path)
        hf_upload(api, scratch_repo, ckpt_file, f"{args.out_prefix}/checkpoint.bin.zst")
        hf_upload(api, scratch_repo, man_file, f"{args.out_prefix}/checkpoint_manifest.json")
        hf_upload(api, scratch_repo, partial_path, f"{args.out_prefix}/{partial_name}")
        dict_path = work / ".dict"
        if dict_path.exists():
            summary["dot_dict_bytes"] = dict_path.stat().st_size
            summary["dot_dict_sha256"] = sha256_file(dict_path)
            hf_upload(api, scratch_repo, dict_path, f"{args.out_prefix}/dot_dict")
            print(f"[PHASE4] persisted .dict ({summary['dot_dict_bytes']} B)", flush=True)
    elif args.mode == "encode" and (work / "archive9").exists():
        arch_out = work / "archive9"
        summary["completed"] = True
        summary["archive9_ckpt_bytes"] = arch_out.stat().st_size
        summary["archive9_ckpt_sha256"] = sha256_file(arch_out)
        if partial_path.exists():
            summary["payload_bytes"] = partial_path.stat().st_size
            summary["payload_sha256"] = sha256_file(partial_path)
            hf_upload(api, scratch_repo, partial_path, f"{args.out_prefix}/payload.bin")
        hf_upload(api, scratch_repo, arch_out, f"{args.out_prefix}/archive9")
    elif args.mode == "decode" and (work / "enwik9_uncompressed").exists():
        dec_out = work / "enwik9_uncompressed"
        dec_bytes = dec_out.stat().st_size
        dec_sha = sha256_file(dec_out)
        summary["completed"] = True
        summary["restored_bytes"] = dec_bytes
        summary["restored_sha256"] = dec_sha
        summary["expected_sha256"] = ENWIK9_SHA256
        summary["exact_match"] = (dec_bytes == ENWIK9_BYTES and dec_sha == ENWIK9_SHA256)
        if not summary["exact_match"]:
            summary_path = work / "hop_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2))
            hf_upload(api, scratch_repo, summary_path, f"{args.out_prefix}/hop_summary.json")
            raise SystemExit(f"Decode hash/size mismatch! got {dec_bytes}B {dec_sha}")
    else:
        if log_path.exists():
            _lt = log_path.read_text(errors="replace")
            _ckpt_lines = [l for l in _lt.splitlines() if "[CMX_CKPT]" in l]
            if _ckpt_lines:
                print("=== ALL [CMX_CKPT] LINES ===", flush=True)
                print("\n".join(_ckpt_lines[:400]), flush=True)
                print("=== END [CMX_CKPT] LINES ===", flush=True)
            print(_lt if len(_lt) <= 12000 else (_lt[:4000] + "\n...[TRUNC]...\n" + _lt[-8000:]), flush=True)
        subprocess.run(["ls", "-la", str(work)], check=False)
        raise SystemExit("Neither checkpoint nor final output was produced")

    summary_path = work / "hop_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    hf_upload(api, scratch_repo, summary_path, f"{args.out_prefix}/hop_summary.json")
    print(json.dumps(summary, indent=2), flush=True)

    # Post-upload rolling retention: keep latest 3 verified hops & prune obsolete runs.
    # Only runs AFTER hop_summary.json + checkpoint/partial are completely uploaded.
    try:
        guard.prune_old_hops(
            api,
            scratch_repo=scratch_repo,
            active_run_prefix=args.out_prefix,
            keep=args.keep_hops,
            prune_other_runs=not args.no_prune_other_runs,
            allow_keep_one=args.allow_keep_one,
        )
    except Exception as exc:
        print(f"[PHASE4 WARN] post-upload prune failed (non-fatal): {exc}", flush=True)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as gf:
            gf.write(f"completed={'true' if summary['completed'] else 'false'}\n")
            gf.write(f"out_prefix={args.out_prefix}\n")


if __name__ == "__main__":
    main()
