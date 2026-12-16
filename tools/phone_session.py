"""One-session on-device benchmark helpers (protocol of runs/export/android_session_2026-10-13).

  order    write <session>/order.txt: all LiteRT variants of each dataset's selected model and the deployed
           variant of each locked baseline, interleaved, round 1 then round 2 in reverse order.
  summary  write <session>/latency_summary.csv: per model id, the median over rounds of the p50 latency at
           1/2/4 threads and of the peak memory (the format make_paper_results reads).

Usage:
  python tools/phone_session.py order --session runs/export/android_session_2026-10-14_sl --datasets sri_lankan
  python tools/phone_session.py summary --session runs/export/android_session_2026-10-14_sl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"tea_leaf_disease": "tld", "tealeafbd": "bd", "sri_lankan": "sl"}


def items(ds: str) -> tuple[list, list]:
    sel = json.loads((ROOT / "runs" / ds / "selection" / "selection.json").read_text())
    m, s = sel["selected_model_id"], sel["selected_seed"]
    run = Path("runs") / "export" / m / f"seed_{s}"
    selected = [(f"{SHORT[ds]}_tau8_{m}_s{s}_{v}", run / f"model_{v}.tflite") for v in ("int8", "fp16", "fp32")]
    baselines = []
    for par in sorted((ROOT / "runs" / "export" / "baselines" / ds).glob("*/seed_*/conversion_parity.json")):
        v = json.loads(par.read_text())["deployed_variant"]
        rel = par.parent.relative_to(ROOT)
        bm, bs = par.parent.parent.name, par.parent.name.replace("seed_", "s")
        baselines.append((f"bl_{SHORT[ds]}_tau8_{bm}_{bs}_{v}", rel / f"model_{v}.tflite"))
    return selected, baselines


def cmd_order(args) -> None:
    per_ds = []
    for ds in args.datasets:
        selected, baselines = items(ds)
        # selected variants spread over the baselines so that drift does not hit one model only
        mixed, step = list(baselines), max(1, len(baselines) // len(selected))
        for i, it in enumerate(selected):
            mixed.insert(i * (step + 1), it)
        per_ds.append(mixed)
    # datasets interleaved round-robin, so that drift within the session is spread over all of them
    order = [it for group in zip(*per_ds) for it in group]
    assert len(order) == sum(map(len, per_ds)), "datasets must have the same number of models"
    for mid, path in order:
        assert (ROOT / path).exists(), path
    args.session.mkdir(parents=True, exist_ok=True)
    lines = [f"round1 {mid} {p.as_posix()}" for mid, p in order] + [f"round2 {mid} {p.as_posix()}" for mid, p in order[::-1]]
    (args.session / "order.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} runs ({len(order)} models x 2 rounds) -> {args.session / 'order.txt'}")


def cmd_summary(args) -> None:
    rows = []
    for f in sorted(args.session.glob("round*/*/android_benchmark.json")):
        d = json.loads(f.read_text())
        rec = {"model_id": d["model_id"], "round": f.parent.parent.name}
        for b in d["benchmarks"]:
            rec[f"p50_{b['threads']}t"] = b["inference_p50_ms"]
            if b["threads"] == 1:  # peak memory: first repetition of the 1-thread run (as in table_edge)
                rec["peak_mb"] = b["repetition_results"][0].get("peak_memory_overall_mb")
        rows.append(rec)
    df = pd.DataFrame(rows)
    out = df.groupby("model_id")[["p50_1t", "p50_2t", "p50_4t", "peak_mb"]].median()
    rounds = df.pivot_table(index="model_id", columns="round", values="p50_2t")
    if rounds.shape[1] == 2:
        dev = (rounds.iloc[:, 0] - rounds.iloc[:, 1]).abs() / rounds.mean(axis=1)
        print(f"round agreement at 2 threads: median {100 * dev.median():.1f}%, max {100 * dev.max():.1f}%")
    out.to_csv(args.session / "latency_summary.csv")
    print(f"{len(out)} models -> {args.session / 'latency_summary.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("order"); o.add_argument("--session", type=Path, required=True)
    o.add_argument("--datasets", nargs="+", required=True, choices=list(SHORT))
    s = sub.add_parser("summary"); s.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    {"order": cmd_order, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
