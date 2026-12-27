"""Reproduce the recommendation experiment matrix and export README figures."""

import argparse
import contextlib
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from env import RecEnv
from pg import SoftmaxPolicy, train_SoftmaxPolicy
from pl import (
    PlackettLucePolicy,
    train_PLPolicy_autoregressively,
    train_PLPolicy_efficiently,
)

ROOT = Path(__file__).resolve().parent


def configurations():
    configs = []
    for lr in (0.01, 0.1, 1.0):
        configs.append(dict(group="single", method="pg", lr=lr, k=1, n_items=800))
    configs.append(dict(group="single", method="regression", lr=0.01, k=1, n_items=800))
    for k in (2, 4, 8):
        configs.append(dict(group="depth", method="swr", lr=0.01, k=k, n_items=800))
    for method in ("exact", "swr"):
        for k in (2, 5, 10, 20):
            configs.append(
                dict(group="efficiency", method=method, lr=0.01, k=k, n_items=1000)
            )
    return configs


def run_id(config, seed):
    return f"{config['group']}_{config['method']}_lr{config['lr']}_k{config['k']}_seed{seed}"


def evaluate(env, policy, k, seed, samples):
    # Separate evaluation RNG; bounded batches avoid huge embedding intermediates.
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(10000 + seed)
        rewards = []
        for start in range(0, samples, 500):
            _, _, reward = env.sample_batch(policy, min(500, samples - start), k, True)
            rewards.append(reward.sum(1))
        values = torch.cat(rewards)
        return values.mean().item(), (values.std(unbiased=True) / samples**0.5).item()


def train(config, seed, args, out):
    name = run_id(config, seed)
    torch.manual_seed(seed)
    env = RecEnv(n_users=300, n_items=config["n_items"], n_dim=10, reward_type="rating")
    cls = SoftmaxPolicy if config["group"] == "single" else PlackettLucePolicy
    policy = cls(
        n_users=300, n_items=config["n_items"], model_dim=14, reward_type="rating"
    )
    initial, _ = evaluate(env, policy, config["k"], seed, args.final_samples)
    trainer, loss_type = {
        "pg": (train_SoftmaxPolicy, "PolicyGradient"),
        "regression": (train_SoftmaxPolicy, "Regression"),
        "swr": (train_PLPolicy_efficiently, "PolicyGradient"),
        "exact": (train_PLPolicy_autoregressively, "AutoRegressive"),
    }[config["method"]]
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        policy, losses, curve, seconds = trainer(
            env,
            policy,
            loss_type=loss_type,
            n_steps=args.steps,
            batch_size=128,
            ranking_length=config["k"],
            learning_rate=config["lr"],
            eval_every=args.eval_every,
            eval_samples=args.eval_samples,
        )
    (out / f"{name}.log").write_text(capture.getvalue())
    if not torch.isfinite(losses).all() or not torch.isfinite(curve).all():
        raise RuntimeError(f"Invalid training run: {name}; see its log")
    final, mc_se = evaluate(env, policy, config["k"], seed, args.final_samples)
    with torch.no_grad():
        logits = policy.base_model(torch.arange(300), requires_grad=False)
        probs = torch.softmax(logits, dim=1)
    if not torch.isfinite(probs).all() or not torch.allclose(
        probs.sum(1), torch.ones(300), atol=1e-5
    ):
        raise RuntimeError(f"Invalid probabilities: {name}")
    metrics = dict(
        **config,
        seed=seed,
        steps=args.steps,
        initial_value=initial,
        final_value=final,
        final_mc_se=mc_se,
        value_per_item=final / config["k"],
        seconds=seconds,
        mean_top1_max=probs.max(1).values.mean().item(),
    )
    data = dict(
        summary=metrics,
        update_counts=list(range(1, args.steps + 1, args.eval_every)),
        eval_values=curve.tolist(),
        losses=losses.tolist(),
    )
    (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    np.savez_compressed(out / f"{name}_probabilities.npz", probabilities=probs.numpy())
    print(
        f"DONE {name}: value={final:.4f} +/- {mc_se:.4f} MC SE; time={seconds:.2f}s",
        flush=True,
    )
    return data, probs.numpy()


def figures(records, out, seed):
    records = [
        (data, probs) for data, probs in records if data["summary"]["seed"] == seed
    ]
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    for group, title in (
        ("single", "Single-item recommendation"),
        ("depth", "Ranking depth"),
    ):
        subset = [(d, p) for d, p in records if d["summary"]["group"] == group]
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for d, _ in subset:
            s = d["summary"]
            label = (
                f"{s['method']} lr={s['lr']}"
                if group == "single"
                else f"SwR k={s['k']}"
            )
            ax.plot(
                d["update_counts"] + [s["steps"]],
                d["eval_values"] + [s["final_value"]],
                label=label,
            )
        ax.set(
            xlabel="Completed updates",
            ylabel="Expected total rating (MC estimate)",
            title=f"{title} · seed {seed}",
        )
        ax.legend()
        ax.grid(alpha=0.2)
        fig.savefig(out / f"{group}_reward.png", dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(
            len(subset), 1, figsize=(10, 2.1 * len(subset)), layout="constrained"
        )
        for ax, (d, probs) in zip(np.atleast_1d(axes), subset):
            s = d["summary"]
            im = ax.imshow(
                probs[:8],
                aspect="auto",
                vmin=0,
                vmax=1,
                cmap="magma",
                interpolation="nearest",
            )
            ax.set(
                title=f"{s['method']} · lr={s['lr']} · k={s['k']}",
                xlabel="Item ID (full catalog)",
                ylabel="User ID (0–7)",
            )
        fig.colorbar(
            im, ax=list(np.atleast_1d(axes)), label="Top-1 probability", shrink=0.8
        )
        fig.savefig(out / f"{group}_probabilities.png", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for method in ("exact", "swr"):
        subset = [
            d["summary"]
            for d, _ in records
            if d["summary"]["group"] == "efficiency"
            and d["summary"]["method"] == method
        ]
        subset.sort(key=lambda s: s["k"])
        for ax, metric, ylabel in zip(
            axes,
            ("seconds", "final_value", "value_per_item"),
            ("Training seconds", "Final total rating", "Final rating per item"),
        ):
            ax.plot(
                [s["k"] for s in subset],
                [s[metric] for s in subset],
                marker="o",
                label=method,
            )
            ax.set(xlabel="Ranking depth k", ylabel=ylabel, xticks=[2, 5, 10, 20])
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(
        f"Exact autoregressive PL vs. Gumbel-top-k + SwR · seed {seed} · 1,000 items"
    )
    fig.savefig(out / "efficiency.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-samples", type=int, default=1000)
    parser.add_argument("--final-samples", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/seed0"))
    args = parser.parse_args()
    if (
        min(args.steps, args.eval_every, args.eval_samples, args.threads) < 1
        or args.final_samples < 2
    ):
        parser.error("counts must be positive and final-samples must be >= 2")
    out = args.output
    if out.exists() and any(out.iterdir()):
        parser.error(
            "output directory must be empty; choose a new directory to preserve prior evidence"
        )
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sources = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in (
            "base.py",
            "env.py",
            "models.py",
            "pg.py",
            "pl.py",
            "experiments.py",
        )
    }
    metadata = dict(
        python=sys.version,
        pytorch=torch.__version__,
        platform=platform.platform(),
        cpu=platform.processor(),
        threads=torch.get_num_threads(),
        interop_threads=1,
        device="cpu",
        n_users=300,
        n_dim=10,
        model_dim=14,
        batch_size=128,
        optimizer="Adagrad",
        weight_decay=1e-5,
        reward_type="rating",
        reward_noise=1.0,
        args={**vars(args), "output": str(out)},
        source_sha256=sources,
    )
    if sys.platform == "darwin":
        metadata["cpu"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "requirements-freeze.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    records = []
    for seed in args.seeds:
        for config in configurations():
            print(f"START {run_id(config, seed)}", flush=True)
            records.append(train(config, seed, args, out))
            summaries = [d["summary"] for d, _ in records]
            with (out / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
                writer.writeheader()
                writer.writerows(summaries)
    figures(records, out, args.seeds[0])
    (out / "COMPLETE").write_text(
        f"{len(records)} runs completed; all losses and curves finite.\n"
    )
    print(f"Saved {len(records)} runs and five figures to {out}", flush=True)


if __name__ == "__main__":
    main()
