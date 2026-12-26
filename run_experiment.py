"""End-to-end runner for the escort (power-law) companding LLM weight quantization experiment."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluate import (
    apply_quantization,
    detect_dtype,
    eval_arc_challenge_acc_norm,
    eval_wikitext_ppl,
    get_quant_linear_modules,
    load_eval_datasets,
    load_model_and_tokenizer,
    profile_and_sample_weights,
    restore_weights,
    tokenize_wiki_test,
)
from src.plot_results import plot_distribution_and_codebooks, plot_results_vs_gamma
from src.quantizers import (
    fit_lloyd_max_1d,
    gamma_tag,
    get_boundaries,
    make_escort_codebook,
    make_normalfloat_codebook,
    packed_weight_gb,
    run_unit_tests,
)

DEFAULT_CONFIG = {
    "seed": 42,
    "model_name": "Qwen/Qwen2.5-3B-Instruct",
    "group_size": 128,
    "bits_list": [3, 4],
    "gammas": [0.0, 0.05, 0.1, 0.2, 1.0 / 3.0, 0.5, 0.7, 1.0],
    "ppl_eval_tokens": 4096,
    "ppl_chunk_size": 512,
    "arc_samples": None,  # None = all 1,172 ARC-Challenge test items
    "calib_samples_total": 4_000_000,
    "n_hist_bins": 2048,
    "eps_floor": 1e-12,
    "lloyd_max_iters": 50,
    "lloyd_max_samples": 200_000,
    "quant_chunk_elems": 4_194_304,
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json_or_empty(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_summary_markdown(results_df: pd.DataFrame, config: dict, out_path: Path) -> None:
    fp16_row = results_df[results_df["bits"] == 16].iloc[0]
    show = results_df[["method", "gamma", "bits", "eff_bits", "sqnr_db", "ppl", "arc_acc_norm", "comp_ratio"]].copy()
    show["gamma"] = show["gamma"].apply(
        lambda g: "—" if g is None or (isinstance(g, float) and math.isnan(g)) else f"{g:.3f}"
    )
    show["sqnr_db"] = show["sqnr_db"].apply(lambda v: "inf" if math.isinf(v) else f"{v:.2f}")
    for col in ["ppl", "arc_acc_norm", "eff_bits", "comp_ratio"]:
        show[col] = show[col].apply(lambda v: f"{v:.4f}")

    lines = [
        "# Escort Companding on LLM Weights — Summary",
        "",
        f"- Model: `{config['model_name']}` | group_size={config['group_size']} | bits={config['bits_list']}",
        f"- WikiText-2 tokens: {config['ppl_eval_tokens']} | ARC items: {int(fp16_row['arc_n'])}",
        "",
        "| " + " | ".join(show.columns) + " |",
        "|" + "|".join(["---"] * len(show.columns)) + "|",
    ]
    for _, row in show.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_headlines(results_df: pd.DataFrame, bits_list: list[int]) -> None:
    fp16_row = results_df[results_df["bits"] == 16].iloc[0]
    print("=" * 72)
    print("HEADLINE FINDINGS")
    print("=" * 72)
    for b in bits_list:
        esc = results_df[(results_df["bits"] == b) & (results_df["method"].str.startswith("escort_"))].sort_values("gamma")
        lm = results_df[(results_df["bits"] == b) & (results_df["method"] == "lloyd_max")].iloc[0]
        nf = results_df[(results_df["bits"] == b) & (results_df["method"] == "nf")].iloc[0]
        unif = esc[esc["gamma"] == 0.0].iloc[0]
        best_ppl = esc.loc[esc["ppl"].idxmin()]
        best_sq = esc.loc[esc["sqnr_db"].idxmax()]
        g_ppl = "1/3" if abs(best_ppl["gamma"] - 1 / 3) < 0.01 else f"{best_ppl['gamma']:.2f}"
        g_sq = "1/3" if abs(best_sq["gamma"] - 1 / 3) < 0.01 else f"{best_sq['gamma']:.2f}"
        print(f"\n{b}-bit (FP16 PPL={fp16_row['ppl']:.2f}, ARC={fp16_row['arc_acc_norm'] * 100:.1f}%):")
        print(f"  Uniform (gamma=0):  PPL={unif['ppl']:>9.2f} | SQNR={unif['sqnr_db']:.2f} dB | ARC={unif['arc_acc_norm'] * 100:.1f}%")
        print(f"  Best PPL:  gamma={g_ppl:<4} PPL={best_ppl['ppl']:>9.2f} | ARC={best_ppl['arc_acc_norm'] * 100:.1f}%")
        print(f"  Best SQNR: gamma={g_sq:<4} SQNR={best_sq['sqnr_db']:.2f} dB")
        print(f"  Lloyd-Max:          PPL={lm['ppl']:>9.2f} | SQNR={lm['sqnr_db']:.2f} dB")
        print(f"  NF:                 PPL={nf['ppl']:>9.2f} | SQNR={nf['sqnr_db']:.2f} dB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Escort (power-law) companding sweep on LLM weights.")
    parser.add_argument("--model", type=str, default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--group-size", type=int, default=DEFAULT_CONFIG["group_size"])
    parser.add_argument("--bits", type=int, nargs="+", default=DEFAULT_CONFIG["bits_list"])
    parser.add_argument("--gammas", type=float, nargs="+", default=DEFAULT_CONFIG["gammas"])
    parser.add_argument("--ppl-eval-tokens", type=int, default=DEFAULT_CONFIG["ppl_eval_tokens"])
    parser.add_argument("--ppl-chunk-size", type=int, default=DEFAULT_CONFIG["ppl_chunk_size"])
    parser.add_argument("--arc-samples", type=int, default=None, help="Omit for all 1,172 test questions.")
    parser.add_argument("--calib-samples", type=int, default=DEFAULT_CONFIG["calib_samples_total"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--out-dir", type=Path, default=Path("./escort_companding_weights/run_simple"))
    parser.add_argument("--skip-unit-tests", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--make-bundle", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "seed": args.seed,
            "model_name": args.model,
            "group_size": args.group_size,
            "bits_list": args.bits,
            "gammas": args.gammas,
            "ppl_eval_tokens": args.ppl_eval_tokens,
            "ppl_chunk_size": args.ppl_chunk_size,
            "arc_samples": args.arc_samples,
            "calib_samples_total": args.calib_samples,
        }
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(out_dir / "config.json", config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = detect_dtype()
    seed_everything(config["seed"])
    print(f"Device: {device} | Dtype: {dtype} | Output dir: {out_dir.resolve()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")

    if not args.skip_unit_tests:
        run_unit_tests(device=device)

    wiki_text, arc_eval = load_eval_datasets(arc_samples=config["arc_samples"])
    model, tokenizer = load_model_and_tokenizer(config["model_name"], dtype=dtype)
    quant_modules = get_quant_linear_modules(model)
    n_quant_params = sum(m.weight.numel() for _, m in quant_modules)
    n_total_params = sum(p.numel() for p in model.parameters())
    backup_gib = sum(m.weight.numel() * m.weight.element_size() for _, m in quant_modules) / (1024 ** 3)
    print(
        f"Quantizable linear modules: {len(quant_modules)} "
        f"({n_quant_params / 1e9:.2f}B / {n_total_params / 1e9:.2f}B params = "
        f"{100.0 * n_quant_params / n_total_params:.1f}% of model)"
    )
    print(f"Backing up {backup_gib:.2f} GiB of pristine linear weights in CPU RAM...")
    orig_weights = {n: m.weight.detach().cpu().clone() for n, m in quant_modules}

    global_samples, _ = profile_and_sample_weights(
        quant_modules,
        orig_weights,
        group_size=config["group_size"],
        total_samples=config["calib_samples_total"],
        seed=config["seed"],
    )
    wiki_ids = tokenize_wiki_test(tokenizer, wiki_text, config["ppl_eval_tokens"])
    print(f"WikiText-2 eval tokens: {wiki_ids.size(1)} | ARC-Challenge eval items: {len(arc_eval)}")

    results_path = out_dir / f"results_simple_arc{config['arc_samples']}.json"
    fp16_linear_gb = (n_quant_params * 2) / (1024 ** 3)
    results = load_json_or_empty(results_path, [])
    done_keys = {(r["method"], r["bits"]) for r in results}

    # FP16 reference
    if ("fp16", 16) not in done_keys:
        restore_weights(quant_modules, orig_weights)
        t0 = time.perf_counter()
        fp16_ppl = eval_wikitext_ppl(model, wiki_ids, device, config["ppl_chunk_size"])
        fp16_arc = eval_arc_challenge_acc_norm(model, tokenizer, arc_eval, device)
        dt = time.perf_counter() - t0
        results.append(
            {
                "method": "fp16",
                "gamma": None,
                "bits": 16,
                "eff_bits": 16.0,
                "sqnr_db": float("inf"),
                "mse": 0.0,
                "ppl": fp16_ppl,
                "arc_acc_norm": fp16_arc,
                "arc_n": len(arc_eval),
                "linear_gb": fp16_linear_gb,
                "comp_ratio": 1.0,
                "eval_sec": dt,
            }
        )
        save_json_atomic(results_path, results)
        done_keys.add(("fp16", 16))
        print(f"[FP16] PPL={fp16_ppl:.3f} | ARC acc_norm={fp16_arc * 100:.1f}% | Linear={fp16_linear_gb:.2f} GB ({dt:.1f}s)")

    # Fit codebooks once per bit-width
    codebooks = {}
    for bits in config["bits_list"]:
        for g in config["gammas"]:
            tag = f"escort_{gamma_tag(g)}"
            cb, _ = make_escort_codebook(
                global_samples,
                bits=bits,
                gamma=g,
                n_bins=config["n_hist_bins"],
                eps_floor=config["eps_floor"],
            )
            codebooks[(tag, bits)] = (cb, get_boundaries(cb), g)
        cb_lm, bd_lm = fit_lloyd_max_1d(
            global_samples,
            bits=bits,
            n_iters=config["lloyd_max_iters"],
            max_samples=config["lloyd_max_samples"],
            seed=config["seed"],
        )
        codebooks[("lloyd_max", bits)] = (cb_lm, bd_lm, None)
        cb_nf, bd_nf = make_normalfloat_codebook(bits=bits)
        codebooks[("nf", bits)] = (cb_nf, bd_nf, None)

    print(f"\n{'Method':<18} | {'Bits':>4} | {'SQNR(dB)':>8} | {'WikiPPL':>9} | {'ARC-norm':>8} | {'Ratio':>5} | {'Sec':>5}")
    print("-" * 78)
    for r in results:
        s_str = "   inf  " if r["bits"] == 16 else f"{r['sqnr_db']:8.2f}"
        print(
            f"{r['method']:<18} | {r['bits']:>4} | {s_str} | {r['ppl']:>9.3f} | "
            f"{r['arc_acc_norm'] * 100:>7.1f}% | {r['comp_ratio']:>4.2f}x | {r['eval_sec']:>5.1f}"
        )

    # Main sweep
    for bits in config["bits_list"]:
        order = [f"escort_{gamma_tag(g)}" for g in config["gammas"]] + ["lloyd_max", "nf"]
        eff_b = bits + 16.0 / config["group_size"]
        lin_gb = packed_weight_gb(n_quant_params, bits, config["group_size"])
        c_ratio = fp16_linear_gb / lin_gb

        for tag in order:
            if (tag, bits) in done_keys:
                continue
            cb, bounds, g_val = codebooks[(tag, bits)]
            t0 = time.perf_counter()
            sqnr, mse, _ = apply_quantization(
                quant_modules,
                orig_weights,
                cb,
                bounds,
                device=device,
                group_size=config["group_size"],
                chunk_elems=config["quant_chunk_elems"],
            )
            ppl = eval_wikitext_ppl(model, wiki_ids, device, config["ppl_chunk_size"])
            arc_acc = eval_arc_challenge_acc_norm(model, tokenizer, arc_eval, device)
            dt = time.perf_counter() - t0

            results.append(
                {
                    "method": tag,
                    "gamma": None if g_val is None else float(g_val),
                    "bits": bits,
                    "eff_bits": eff_b,
                    "sqnr_db": float(sqnr),
                    "mse": float(mse),
                    "ppl": float(ppl),
                    "arc_acc_norm": float(arc_acc),
                    "arc_n": len(arc_eval),
                    "linear_gb": float(lin_gb),
                    "comp_ratio": float(c_ratio),
                    "eval_sec": float(dt),
                }
            )
            save_json_atomic(results_path, results)
            done_keys.add((tag, bits))
            print(
                f"{tag:<18} | {bits:>4} | {sqnr:>8.2f} | {ppl:>9.3f} | "
                f"{arc_acc * 100:>7.1f}% | {c_ratio:>4.2f}x | {dt:>5.1f}"
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "summary_simple.csv", index=False)
    write_summary_markdown(results_df, config, out_dir / "summary.md")
    print_headlines(results_df, config["bits_list"])

    plots_dir = out_dir / "plots"
    if not args.skip_plots:
        plot_distribution_and_codebooks(global_samples, codebooks, plots_dir / "01_distribution_and_codebooks.png")
        plot_results_vs_gamma(results_df, config["bits_list"], plots_dir / "02_results_vs_gamma.png")
        print(f"Saved plots to {plots_dir.resolve()}")

    if args.make_bundle:
        bundle_dir = out_dir / "_bundle"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["config.json", "summary_simple.csv", results_path.name, "summary.md"]:
            src = out_dir / fname
            if src.exists():
                shutil.copy2(src, bundle_dir / fname)
        if plots_dir.exists():
            shutil.copytree(plots_dir, bundle_dir / "plots")
        zip_path = shutil.make_archive(str(out_dir / "results_bundle_simple"), "zip", root_dir=bundle_dir)
        print(f"Exported results bundle: {Path(zip_path).resolve()}")


if __name__ == "__main__":
    main()
