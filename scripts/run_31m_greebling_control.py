#!/usr/bin/env python3
"""
4-Arm Zero-Confound 31.48M Causal Control for 'Progressive Greebling':
  1. flat          : Constant w_bar, fixed maxN=6
  2. reverse       : Quadrivium -> Trivium + 10% flat tail, fixed maxN=6
  3. flat_depth    : Constant w_bar + DepthCurr (maxN 2->3->4->6)
  4. spiral_depth  : ABABCBCDCDEDEFG Spiral + DepthCurr (maxN 2->3->4->6) + 10% flat tail

All 4 arms share identical seed=1337, identical integrated 7-Art marginal w_bar,
and identical 3,200-step (52.43M tok) budget. Saves 20 weight-only snapshots per arm
(every 160 steps = 5%) onto Akashic (~5 GB total) for direct side-by-side
Progressive Greebling spectral lock-in & RankMe comparison.
"""
import json, os, re, shutil, subprocess, time

BRAID = "/home/m/Code/Braid/desktop/build_cli/braid_cli"
DATA_DIR = "/run/media/m/Lore/braid_pretrain/liberal_arts"
VAL_SUITE = "/run/media/m/Lore/braid_pretrain/curriculum/val"
OUT_ROOT = "/run/media/m/Akashic/ML/Braid/greebling_ab31m"

ARMS = [
    ("flat",         f"{DATA_DIR}/ab_flat_exact.json",       False),
    ("reverse",      f"{DATA_DIR}/ab_tq_reverse.json",       False),
    ("flat_depth",   f"{DATA_DIR}/ab_flat_depth.json",       True),
    ("spiral_depth", f"{DATA_DIR}/ab_tq_spiral_depth.json",  True),
]
TOTAL_STEPS = 3200
SAVE_EVERY = 160  # 20 snapshots per arm (5%, 10%, ..., 100%)
GPU_ID = "0"      # RTX 4090 in CUDA order


def run_arm(name: str, sched_path: str, use_depth: bool):
    run_out = os.path.join(OUT_ROOT, name)
    snap_dir = os.path.join(run_out, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    log_path = os.path.join(OUT_ROOT, f"{name}.log")

    # Skip if all 20 snapshots already exist
    if os.path.exists(os.path.join(snap_dir, f"step_{TOTAL_STEPS:05d}.safetensors")):
        print(f"[SKIP] {name} already complete!", flush=True)
        return

    # Clean partial run dir to guarantee deterministic seed=1337 start
    for fn in ("model.safetensors", "optimizer.bin", "braid_meta.json", "config.json"):
        p = os.path.join(run_out, fn)
        if os.path.exists(p):
            os.remove(p)

    cmd = [
        BRAID, "--pretrain-toroid",
        "--run-name", name,
        "--data-dir", DATA_DIR,
        "--run-dir", OUT_ROOT,
        "--eval-suite", VAL_SUITE,
        "--curriculum-file", sched_path,
        "--curriculum-steps", str(TOTAL_STEPS),
        "--dim", "384", "--heads", "6", "--kv-heads", "2", "--head-dim", "64", "--ffn", "1024",
        "--pre-layers", "2", "--core-layers", "4", "--coda-layers", "2",
        "--seq-len", "512", "--batch-size", "8", "--grad-accum", "4",
        "--passes", "6", "--bptt-steps", "3", "--aux-pass0", "0.15", "--aux-every", "4",
        "--steps", str(TOTAL_STEPS), "--warmup", "150",
        "--eval-every", "640", "--save-every", str(SAVE_EVERY),
        "--lr", "1e-3", "--min-lr", "1e-4", "--muon-lr-mult", "2.5", "--wd", "0.1",
        "--seed", "1337", "--no-symlink", "--gpu", GPU_ID,
    ]
    if use_depth:
        cmd.append("--depth-curriculum")

    t0 = time.time()
    print(f"\n=== LAUNCHING 31M ARM: {name} (depth={use_depth}) ===", flush=True)
    snaps = 0
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if "[EVAL" in line or "[SUITE" in line or "CUDA initialized" in line:
                print("  " + line.strip(), flush=True)
            if "[CKPT] Saved resumable checkpoint" in line:
                meta_p = os.path.join(run_out, "braid_meta.json")
                wt_p = os.path.join(run_out, "model.safetensors")
                if os.path.exists(meta_p) and os.path.exists(wt_p):
                    st = json.load(open(meta_p))["step"]
                    dst = os.path.join(snap_dir, f"step_{st:05d}.safetensors")
                    shutil.copy2(wt_p, dst)
                    shutil.copy2(meta_p, os.path.join(snap_dir, f"step_{st:05d}_meta.json"))
                    cfg_p = os.path.join(run_out, "config.json")
                    if os.path.exists(cfg_p) and not os.path.exists(os.path.join(snap_dir, "config.json")):
                        shutil.copy2(cfg_p, os.path.join(snap_dir, "config.json"))
                    snaps += 1
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Arm {name} exited with code {rc}")
    # Remove large optimizer.bin once finished to keep Akashic tidy
    opt_p = os.path.join(run_out, "optimizer.bin")
    if os.path.exists(opt_p):
        os.remove(opt_p)
    print(f"=== FINISHED {name}: {snaps} snapshots saved in {time.time()-t0:.1f}s ===", flush=True)


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    t_all = time.time()
    for name, sched, use_depth in ARMS:
        run_arm(name, sched, use_depth)
    print(f"\nALL 4 ARMS COMPLETED in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
