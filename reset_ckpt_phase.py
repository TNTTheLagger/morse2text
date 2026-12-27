from __future__ import annotations

import argparse
import os
import shutil
import sys
import torch


def main() -> None:
    p = argparse.ArgumentParser(description="Reset curriculum phase metadata in a .pt checkpoint without touching model weights.")
    p.add_argument("checkpoint", help="Path to the .pt checkpoint (e.g. morse_128x16.pt)")
    p.add_argument("--phase", type=int, default=1, help="Target curriculum phase to set (default: 1)")
    p.add_argument("--num-phases", type=int, default=7, help="Total curriculum phases (default: 7)")
    p.add_argument("--lr", type=float, default=None, help="Optional: reset optimizer learning rate (e.g. 5e-4 or 1e-3)")
    p.add_argument("--reset-best", action="store_true", help="Also reset best_val_loss / best_cer so new checkpoints save cleanly")
    p.add_argument("--reset-epoch", action="store_true", help="Also reset epoch counter to 0 (keeps weights)")
    p.add_argument("--out", default=None, help="Optional output path (defaults to overwriting after making a .bak copy)")
    args = p.parse_args()

    if not os.path.exists(args.checkpoint):
        sys.exit(f"File not found: {args.checkpoint}")

    out_path = args.out or args.checkpoint
    if args.out is None:
        bak_path = args.checkpoint + ".bak"
        if not os.path.exists(bak_path):
            shutil.copy2(args.checkpoint, bak_path)
            print(f"Backup saved to: {bak_path}")
        else:
            print(f"Backup already exists at: {bak_path} (leaving existing backup untouched)")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        sys.exit(f"Expected a dict checkpoint, got {type(ckpt).__name__}")

    print("Before:")
    for k in ("epoch", "current_phase", "num_phases", "mastery_streak", "best_cer", "best_val_loss"):
        if k in ckpt:
            print(f"  {k}: {ckpt[k]}")

    ckpt["current_phase"] = int(args.phase)
    ckpt["num_phases"] = int(args.num_phases)
    ckpt["mastery_streak"] = 0

    # Reset plateau scheduler state if present so it doesn't immediately cut LR
    for k, v in ckpt.items():
        if isinstance(v, dict) and "num_bad_epochs" in v:
            v["num_bad_epochs"] = 0
            if "best" in v:
                v["best"] = float("inf")
            print(f"  Reset scheduler state in '{k}'")

    if args.lr is not None:
        for k, v in ckpt.items():
            if isinstance(v, dict) and isinstance(v.get("param_groups"), list):
                for pg in v["param_groups"]:
                    if isinstance(pg, dict) and "lr" in pg:
                        pg["lr"] = float(args.lr)
                print(f"  Set optimizer LR in '{k}' -> {args.lr:.2e}")

    if args.reset_best:
        if "best_val_loss" in ckpt:
            ckpt["best_val_loss"] = float("inf")
        if "best_cer" in ckpt:
            ckpt["best_cer"] = float("inf")

    if args.reset_epoch and "epoch" in ckpt:
        ckpt["epoch"] = 0

    torch.save(ckpt, out_path)

    print("After:")
    for k in ("epoch", "current_phase", "num_phases", "mastery_streak", "best_cer", "best_val_loss"):
        if k in ckpt:
            print(f"  {k}: {ckpt[k]}")
    print(f"Saved updated checkpoint to: {out_path} (model weights untouched)")


if __name__ == "__main__":
    main()