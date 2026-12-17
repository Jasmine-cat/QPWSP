"""Rebuild evaluation assets and verify the two fixed layouts in Fig. 4."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile

from src.experiments.settings import ROOT


@contextmanager
def _add_to_existing_demand(wn, node_id, flow):
    """Apply the nominal CY-DMA case's leak increment."""
    category = wn.get_node(node_id).demand_timeseries_list[0]
    initial = category.base_value
    category.base_value = initial + flow
    try:
        yield wn
    finally:
        category.base_value = initial


def _check_inp(path):
    inventory = ROOT / "data" / "benchmark_inputs.csv"
    with inventory.open(encoding="utf-8", newline="") as handle:
        entry = next(row for row in csv.DictReader(handle) if row["network"] == "CY-DMA")
    if not path.is_file():
        raise ValueError("Supply the CY-DMA benchmark INP with --inp or put it at data/networks/CY_DMA.inp.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("The INP fingerprint differs from the CY-DMA benchmark entry in data/benchmark_inputs.csv.")


def _evaluate(inp, work, layouts):
    import numpy as np
    from wntr.network import WaterNetworkModel
    from src.data.loaders import build_junction_hop_dist_from_edges
    from src.data.preprocessing import get_base_features_fromInp
    from src.data.residual_assets import load_residual_assets
    from src.experiments._placement import _graph, _layout, _scores
    from src.hydraulics.residual_generator import generate_RS_from_inp

    features = work / "features"
    features.mkdir()
    get_base_features_fromInp(str(inp), str(features))
    calibration = json.loads((features / "CY_DMAq0.json").read_text(encoding="utf-8"))
    model = WaterNetworkModel(str(inp))
    positive = [model.get_node(node).demand_timeseries_list[0].base_value
                for node in model.junction_name_list
                if model.get_node(node).demand_timeseries_list[0].base_value > 0]
    q0 = float(np.mean(positive)) * float(calibration["chosen_beta"])
    levels = [q0 * factor for factor in (0.25, 0.5, 1.0, 2.0)]
    residuals = work / "evaluation.npz"
    generate_RS_from_inp(str(inp), str(residuals), node_features_dir=str(features),
                         n_leak_levels=len(levels), fixed_q_levels=levels,
                         _leak_context=_add_to_existing_demand)
    graph = _graph(inp, features / "CY_DMA_node_features.csv")
    ids = list(map(str, graph[8]))
    distance = build_junction_hop_dist_from_edges(
        N_all=len(graph[3]), edges_idx=graph[5], junction_idx=graph[7],
        include_reservoir_in_paths=True, unreachable_penalty=len(ids))
    assets = load_residual_assets(residuals).aligned(ids)
    return {name: _scores(_layout(path, ids), assets.R, assets.S, assets.valid_scenarios,
                          graph, distance)
            for name, path in layouts.items()}


def reproduce_cli(argv):
    parser = argparse.ArgumentParser(prog="python run.py reproduce-cy-dma", description=__doc__)
    parser.add_argument("--inp", type=Path, default=ROOT / "data" / "networks" / "CY_DMA.inp")
    args = parser.parse_args(argv)
    try:
        _check_inp(args.inp)
    except ValueError as exc:
        parser.error(str(exc))

    examples = ROOT / "examples"
    reference = json.loads((examples / "cy_dma_fig4_reference.json").read_text(encoding="utf-8"))
    layouts = {"HIGNO": examples / "cy_dma_layout.csv",
               "Classical": examples / "cy_dma_classical_layout.csv"}
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    print("Rebuilding CY-DMA evaluation inputs and scoring the fixed layouts...", flush=True)
    with tempfile.TemporaryDirectory(prefix="cy-dma-", dir=out_dir) as folder:
        # Also place EPANET intermediates under the checkout for this standalone command.
        previous = tempfile.tempdir
        tempfile.tempdir = folder
        try:
            inp = Path(folder) / "CY_DMA.inp"
            inp.write_bytes(args.inp.read_bytes())
            with redirect_stdout(io.StringIO()):
                scores = _evaluate(inp, Path(folder), layouts)
        finally:
            tempfile.tempdir = previous

    matched = all(row["valid_cases"] == reference["valid_cases"]
                  and all(math.isclose(row[k], v, rel_tol=0, abs_tol=reference["absolute_tolerance"])
                          for k, v in reference["scores"][name].items())
                  for name, row in scores.items())
    print(json.dumps({"network": "CY-DMA", "matches_reference": matched, "scores": scores}, indent=2))
    if not matched:
        raise SystemExit("CY-DMA scores differ from the fixed-layout reference.")
