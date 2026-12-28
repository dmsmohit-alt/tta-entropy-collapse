"""Run TTA methods over a continual CIFAR-10-C stream and log per-step metrics.

Usage:
    python scripts/run_stream.py --config configs/stream_tent.yaml [key=value ...]
    python scripts/run_stream.py --config configs/stream_smoke.yaml           # tiny plumbing run
Every (method, seed) writes results/<experiment.name>/<method>/<confighash>_seed<N>/ with
config.yaml, metrics.csv (one row per batch), summary.json, run.log. All methods see the IDENTICAL
stream for a given seed (the stream depends only on the seed, not on the method).
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from src.data.tensors import to_tensor
from src.data.stream import iter_stream, spec_from_cfg, steps_per_cycle, total_steps
from src.metrics.collapse import CollapseDetector, EmaMarginal, batch_metrics
from src.models.loader import load_source_model
from src.tta import EATA, PeriodicReset, build_method
from src.tta.eata import compute_bn_fisher
from src.utils.config import load_config, make_run_dir, save_config
from src.utils.run_logger import RunLogger, get_text_logger
from src.utils.seeding import seed_everything


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def _maybe_init_eata_fishers(
    tta: object,
    cfg: dict,
    tta_cfg: dict,
    base_model: torch.nn.Module,
    device: torch.device,
    log,
) -> None:
    """Populate diagonal BN Fisher weights for EATA from clean CIFAR-10/100 training batches (no test overlap)."""
    inner = tta.inner if isinstance(tta, PeriodicReset) else tta
    if not isinstance(inner, EATA) or inner.fisher_alpha <= 0.0 or inner.fishers:
        return
    dataset = str(cfg.get("data", {}).get("dataset", "cifar10c")).lower().replace("-", "").replace("_", "")
    if dataset not in ("cifar10c", "cifar100c"):
        return
    from torchvision.datasets import CIFAR10, CIFAR100
    root = Path(cfg["data"]["root"]).parent
    ds_cls = CIFAR10 if dataset == "cifar10c" else CIFAR100
    ds = ds_cls(str(root), train=True, download=False)
    n_imgs = min(len(ds.data), int(tta_cfg.get("fisher_samples", 2000)))
    bs = int(cfg["stream"]["batch_size"])
    batches = []
    for i in range(0, n_imgs, bs):
        xb = torch.from_numpy(ds.data[i:i + bs]).permute(0, 3, 1, 2).contiguous().to(device).float().div_(255.0)
        batches.append(xb)
    if not batches:
        raise RuntimeError(f"No clean {dataset} training images available for EATA Fisher warmup.")
    fishers = compute_bn_fisher(copy.deepcopy(base_model), batches)
    inner.fishers = {k: v.to(device) for k, v in fishers.items()}
    log.info("EATA: computed BN Fisher on %d clean %s TRAINING samples (train=True, %d batches, zero test overlap)", n_imgs, dataset, len(batches))


def run_one(cfg: dict, method: str, seed: int, base_model: torch.nn.Module, model_info: dict,
            device: torch.device) -> dict:
    run_cfg = {k: cfg[k] for k in ("data", "stream", "model", "metrics", "compute") if k in cfg}
    run_cfg["experiment"] = {"name": f"{cfg['experiment']['name']}/{method}",
                             "results_dir": cfg["experiment"]["results_dir"]}
    run_cfg["method"] = method
    run_cfg["tta"] = cfg.get("tta", {}).get(method, {})
    run_dir = make_run_dir(run_cfg, seed)                 # folder name = hash of config WITHOUT the seed + _seedN
    save_config({**run_cfg, "seed": seed}, run_dir)       # saved config does include the seed
    if cfg["experiment"].get("skip_existing", False) and (run_dir / "summary.json").exists():
        print(f"skip (exists): {run_dir}")
        return json.loads((run_dir / "summary.json").read_text())

    log = get_text_logger(f"run.{method}.{seed}", run_dir / "run.log")
    seed_everything(seed, deterministic=bool(cfg["compute"]["deterministic"]))
    tta = build_method(method, copy.deepcopy(base_model), run_cfg["tta"])
    _maybe_init_eata_fishers(tta, cfg, run_cfg["tta"], base_model, device, log)
    inner_tta = tta.inner if isinstance(tta, PeriodicReset) else tta
    is_eata = isinstance(inner_tta, EATA)
    eata_kept1_total = 0
    eata_kept2_total = 0
    spec = spec_from_cfg(cfg, seed)
    n_steps = total_steps(spec)
    mcfg = cfg["metrics"]
    layout = cfg["compute"].get("input_layout", "as_is")
    ema = EmaMarginal(float(mcfg["ema_decay"]))
    det = CollapseDetector(float(mcfg["collapse_top_frac"]), int(mcfg["collapse_patience"]))
    err_sum: dict[int, float] = {}
    cnt: dict[int, int] = {}
    topfrac_by_cycle: dict[int, list[float]] = {}
    conf_by_cycle: dict[int, np.ndarray] = {}       # per-cycle confusion matrix [true, predicted]: tells WHY error is high at a balanced marginal
    max_top, last_h_ema, last_h_batch, diverged_step = 0.0, float("nan"), float("nan"), None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log.info("%s seed=%d | %d steps (%d per cycle) | trainable params %d | device %s",
             method, seed, n_steps, steps_per_cycle(spec), tta.n_adapted_params, device)
    t0 = time.time()
    step_times: list[float] = []
    with RunLogger(run_dir) as rl:
        t_prev = time.perf_counter()
        for batch in iter_stream(spec):
            if is_eata:
                prev_k1 = inner_tta.num_samples_update_1
                prev_k2 = inner_tta.num_samples_update_2
            logits = tta(to_tensor(batch.x, device, layout))
            if is_eata:
                cur_k1 = inner_tta.num_samples_update_1
                cur_k2 = inner_tta.num_samples_update_2
                eata_kept1_total += cur_k1 if cur_k1 < prev_k1 else (cur_k1 - prev_k1)
                eata_kept2_total += cur_k2 if cur_k2 < prev_k2 else (cur_k2 - prev_k2)
            lg = logits.float().cpu().numpy()
            if not np.isfinite(lg).all():                 # numerical blow-up: record and stop, do not hide it
                diverged_step = batch.step
                log.warning("non-finite logits at step %d: stopping this run", batch.step)
                break
            m, pbar = batch_metrics(lg, batch.y)
            cm = conf_by_cycle.setdefault(batch.cycle, np.zeros((lg.shape[1], lg.shape[1]), dtype=np.int64))
            np.add.at(cm, (np.asarray(batch.y, dtype=np.int64), lg.argmax(1)), 1)
            h_ema = ema.update(pbar)
            det.update(batch.step, m["top_frac"])
            now = time.perf_counter()                     # .cpu() above already synchronised the GPU
            step_times.append(now - t_prev)               # data fetch + transfer + forward/update + metrics
            t_prev = now
            rl.log_step(batch.step, {"cycle": batch.cycle, "corruption": batch.corruption, **m,
                                     "H_bar_ema": h_ema, "collapsed_flag": int(det.collapsed),
                                     "step_seconds": step_times[-1]})
            n = len(batch.y)
            err_sum[batch.cycle] = err_sum.get(batch.cycle, 0.0) + m["online_err"] * n
            cnt[batch.cycle] = cnt.get(batch.cycle, 0) + n
            topfrac_by_cycle.setdefault(batch.cycle, []).append(m["top_frac"])
            max_top, last_h_ema, last_h_batch = max(max_top, m["top_frac"]), h_ema, m["H_bar_batch"]
            if batch.step % max(1, n_steps // 20) == 0:
                log.info("step %d/%d cycle %d %-18s err=%.3f H_bar_ema=%.3f top_frac=%.2f",
                         batch.step, n_steps, batch.cycle, batch.corruption, m["online_err"], h_ema, m["top_frac"])
        seconds = time.time() - t0
        cycles = sorted(cnt)
        err_by_cycle = [err_sum[c] / cnt[c] for c in cycles]
        summary = {
            "method": method, "seed": seed, "steps_done": int(sum(cnt.values()) // max(1, spec.batch_size)),
            "steps_planned": n_steps, "diverged_step": diverged_step,
            "overall_err": float(sum(err_sum.values()) / max(1, sum(cnt.values()))),
            "err_by_cycle": err_by_cycle,
            "err_last_cycle": err_by_cycle[-1] if err_by_cycle else None,
            "final_acc_last_cycle": (1.0 - err_by_cycle[-1]) if err_by_cycle else None,
            "max_top_frac": max_top,
            "mean_top_frac_last_cycle": float(np.mean(topfrac_by_cycle[cycles[-1]])) if cycles else None,
            "final_H_bar_ema": last_h_ema, "final_H_bar_batch": last_h_batch,
            "collapsed": det.collapsed, "time_to_collapse_start": det.start_step, "time_to_collapse_detect": det.detect_step,
            "collapse_rule": {"top_frac_gt": mcfg["collapse_top_frac"], "consecutive_batches": mcfg["collapse_patience"]},
            "input_layout": layout, "deterministic": bool(cfg["compute"]["deterministic"]),
            "tta_cfg": run_cfg["tta"], "n_resets": getattr(tta, "n_resets", 0),
            "eata_kept1_frac": (eata_kept1_total / max(1, sum(cnt.values()))) if is_eata else None,
            "eata_kept2_frac": (eata_kept2_total / max(1, sum(cnt.values()))) if is_eata else None,
            "n_adapted_params": tta.n_adapted_params, "seconds": seconds,
            "step_seconds_first5_mean": float(np.mean(step_times[:5])) if step_times else None,
            "step_seconds_median": float(np.median(step_times)) if step_times else None,
            "step_seconds_mean_after_first5": float(np.mean(step_times[5:])) if len(step_times) > 5 else None,
            "peak_cuda_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
            "model": model_info, "torch": torch.__version__, "cuda": torch.version.cuda, "git_commit": git_commit(),
        }
        rl.write_summary(summary)
        if conf_by_cycle:
            np.save(run_dir / "confusion_by_cycle.npy", np.stack([conf_by_cycle[c] for c in sorted(conf_by_cycle)]))   # [cycle, true, pred]
    log.info("done: overall_err=%.4f last_cycle_err=%s collapsed=%s start=%s", summary["overall_err"],
             summary["err_last_cycle"], summary["collapsed"], summary["time_to_collapse_start"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stream_tent.yaml")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides, e.g. stream.num_cycles=3 methods=[tent]")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    device = pick_device(cfg["compute"]["device"])
    base_model, model_info = load_source_model(cfg["model"], device)
    for method in cfg["methods"]:
        for seed in cfg["experiment"]["seeds"]:
            run_one(cfg, method, int(seed), base_model, model_info, device)


if __name__ == "__main__":
    main()
