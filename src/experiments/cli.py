"""Prepare inputs, place sensors, or score a fixed layout."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.experiments.settings import ROOT, load_profile

METHODS = {"HIGNO": "A0_gnn", "LS": "A1_qubo", "GA": "A2_ga",
           "GS": "A4_greedy_swap", "DE": "A5_de"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "assets", "compare", "objective", "ablation", "demand-shift"])
    parser.add_argument("--nets", nargs="+", required=True, help="INP file stems.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--budget", type=int, help="Sensor count. Defaults to the example profile value.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Seeds for your own run.")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--cpu", action="store_true", help="Run on CPU with one configured compute thread.")
    for name in ("inp-dir", "features-dir", "assets-dir", "output-dir", "shifted-assets-dir", "layout"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--demand-multiplier", type=float,
                        help="Generate one illustrative shifted condition with a uniform demand multiplier.")
    args = parser.parse_args()
    if args.cpu:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    profile = load_profile(args.config)
    paths = profile["paths"]
    inp_dir = args.inp_dir or ROOT / paths["networks"]
    feature_dir = args.features_dir or ROOT / paths["features"]
    asset_dir = args.assets_dir or ROOT / paths["assets"]
    out_dir = args.output_dir or ROOT / paths["results"]
    experiment = profile["experiment"]
    budget = experiment["K"] if args.budget is None else args.budget
    seeds = args.seeds or experiment["seed_list"]
    stage = args.stage
    if budget < 1:
        parser.error("--budget must be positive.")
    if stage == "demand-shift" and (not args.layout or not args.shifted_assets_dir or len(args.nets) != 1):
        parser.error("demand-shift requires one network, --layout and --shifted-assets-dir.")
    if args.demand_multiplier is not None and stage != "demand-shift":
        parser.error("--demand-multiplier is only valid for demand-shift.")

    for net in args.nets:
        inp = inp_dir / f"{net}.inp"
        nodes = feature_dir / f"{net}_node_features.csv"
        h = asset_dir / f"{net}_H.npz"
        rs = asset_dir / f"{net}_RS.npz"
        if stage == "prepare":
            from src.data.preprocessing import get_base_features_fromInp
            if nodes.exists() or (feature_dir / f"{net}q0.json").exists():
                raise FileExistsError(f"Use a new features directory to prepare {net}.")
            get_base_features_fromInp(str(inp), str(feature_dir))
        elif stage == "assets":
            from src.hydraulics.h_response import generate_H_from_inp
            from src.hydraulics.residual_generator import generate_RS_from_inp
            if h.exists() or rs.exists():
                raise FileExistsError(f"Use a new assets directory for {net}.")
            p = profile["hydraulics"]
            common = dict(inp_path=str(inp), node_features_dir=str(feature_dir))
            generate_H_from_inp(out_npz=str(h), h_ref_factor=p["h_ref_factor"],
                                h_recovery_factors=tuple(p["h_recovery_factors"]), **common)
            generate_RS_from_inp(out_npz=str(rs), n_leak_levels=p["rs_n_levels"],
                                 factor_min=p["rs_factor_min"], factor_max=p["rs_factor_max"],
                                 rs_high_failure_retry_factor=p["rs_group_retry_factor"], **common)
        else:
            from src.experiments._placement import run_benchmark
            run_benchmark(stage, args, profile, net, inp, nodes, h, rs, out_dir / stage, budget, seeds)
