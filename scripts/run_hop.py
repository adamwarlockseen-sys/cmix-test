#!/usr/bin/env python3
"""Bounded Phase 3 checkpoint/restore hop runner with HF retry and telemetry."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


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
    retry_call(_dl, f"download {repo_path}")


def hf_upload(api: HfApi, repo_id: str, local_path: Path, repo_path: str):
    def _up():
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="dataset",
        )
    retry_call(_up, f"upload {repo_path}")


def run_monitored(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path):
    time_out = cwd / "usr_bin_time.txt"
    full_cmd = ["/usr/bin/time", "-v", "-o", str(time_out), *cmd]
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            full_cmd, cwd=str(cwd), env=env, stdout=logf, stderr=subprocess.STDOUT
        )
        peak_rss_kib = 0
        peak_swap_kib = 0
        while True:
            ret = proc.poll()
            status_p = Path(f"/proc/{proc.pid}/status")
            if status_p.exists():
                try:
                    txt = status_p.read_text()
                    for line in txt.splitlines():
                        if line.startswith("VmRSS:"):
                            peak_rss_kib = max(peak_rss_kib, int(line.split()[1]))
                        elif line.startswith("VmSwap:"):
                            peak_swap_kib = max(peak_swap_kib, int(line.split()[1]))
                except OSError:
                    pass
            if ret is not None:
                break
            time.sleep(2.0)
    wall_s = time.monotonic() - t0
    if ret != 0:
        print(log_path.read_text()[-4000:], flush=True)
        subprocess.run(["ls", "-la", str(cwd)], check=False)
        subprocess.run(["sha256sum", str(cmd[0])], check=False)
        gdb_cmd = ["gdb", "-batch", "-ex", f"run {' '.join(cmd[1:])}", "-ex", "bt", str(cmd[0])]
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
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--inputs-prefix", required=True)
    ap.add_argument("--resume-prefix", default="")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--ckpt-at", type=int, default=0)
    ap.add_argument("--input-name", required=True)
    ap.add_argument("--input-repo-path", default="")
    ap.add_argument("--output-name", required=True)
    ap.add_argument("--work-dir", default="/mnt/work/run")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    ckpt_out = work / "ckpt_out"
    ckpt_in = work / "ckpt_in"
    ckpt_out.mkdir(parents=True, exist_ok=True)
    ckpt_in.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=os.environ["HF_TOKEN"])

    bin_path = work / "cmix_ckpt"
    weights_path = work / "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
    in_path = work / args.input_name
    out_path = work / args.output_name

    hf_download(api, args.hf_repo, f"{args.inputs_prefix}/cmix_ckpt", bin_path)
    os.chmod(bin_path, 0o755)
    hf_download(
        api,
        args.hf_repo,
        f"{args.inputs_prefix}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
        weights_path,
    )
    in_repo_path = args.input_repo_path or f"{args.inputs_prefix}/{args.input_name}"
    hf_download(api, args.hf_repo, in_repo_path, in_path)

    env = os.environ.copy()
    partial_name = f"{args.output_name}.cmix.temp" if args.mode == "decode" else args.output_name
    partial_path = work / partial_name
    if args.resume_prefix:
        hf_download(api, args.hf_repo, f"{args.resume_prefix}/checkpoint.bin.zst", ckpt_in / "checkpoint.bin.zst")
        hf_download(api, args.hf_repo, f"{args.resume_prefix}/checkpoint_manifest.json", ckpt_in / "checkpoint_manifest.json")
        hf_download(api, args.hf_repo, f"{args.resume_prefix}/{partial_name}", partial_path)
        env["CMX_CKPT_RESUME_DIR"] = str(ckpt_in)

    if args.ckpt_at > 0:
        env["CMX_CKPT_AT"] = str(args.ckpt_at)
        env["CMX_CKPT_OUT_DIR"] = str(ckpt_out)

    flag = "-c" if args.mode == "encode" else "-d"
    log_path = work / "hop.log"
    telemetry = run_monitored([str(bin_path), flag, str(in_path), str(out_path)], work, env, log_path)
    subprocess.run(["sync"], check=False)

    active_out = partial_path if args.ckpt_at > 0 else out_path
    active_name = partial_name if args.ckpt_at > 0 else args.output_name
    out_sha = sha256_file(active_out)
    out_bytes = active_out.stat().st_size
    summary = {
        "mode": args.mode,
        "ckpt_at": args.ckpt_at,
        "resume_prefix": args.resume_prefix,
        "out_prefix": args.out_prefix,
        "output_name": active_name,
        "output_bytes": out_bytes,
        "output_sha256": out_sha,
        "telemetry": telemetry,
    }

    if args.ckpt_at > 0:
        ckpt_file = ckpt_out / "checkpoint.bin.zst"
        man_file = ckpt_out / "checkpoint_manifest.json"
        if not ckpt_file.exists() or not man_file.exists():
            raise SystemExit("Expected checkpoint files were not created")
        summary["checkpoint_bytes"] = ckpt_file.stat().st_size
        summary["checkpoint_sha256"] = sha256_file(ckpt_file)
        summary["manifest"] = json.loads(man_file.read_text())
        hf_upload(api, args.hf_repo, ckpt_file, f"{args.out_prefix}/checkpoint.bin.zst")
        hf_upload(api, args.hf_repo, man_file, f"{args.out_prefix}/checkpoint_manifest.json")

    hf_upload(api, args.hf_repo, active_out, f"{args.out_prefix}/{active_name}")
    summary_path = work / "hop_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    hf_upload(api, args.hf_repo, summary_path, f"{args.out_prefix}/hop_summary.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
