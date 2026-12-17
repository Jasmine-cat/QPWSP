"""Placement and evaluation workflows behind the public command."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.data.loaders import (
    _guess_edge_features_csv_from_nodes_csv, build_junction_hop_dist_from_edges,
    load_graph_data, load_H_for_nodes,
)
from src.data.residual_assets import load_residual_assets
from src.evaluation.protocol import localization_error_rate_with_topo
from src.experiments.cli import METHODS
from src.optimization.information_theory import rank_sensors
from src.qubo.objective import build_Q_total
from src.qubo.topology import build_junction_edge_list_from_full_edges, undirected_unique_edges


def _graph(inp, nodes):
    return load_graph_data(nodes_csv=str(nodes), inp_path=str(inp), drop_non_junction=False,
                           edge_feat_csv=_guess_edge_features_csv_from_nodes_csv(str(nodes)))


def _forward_qubo(matrix, budget):
    available = np.ones(len(matrix), dtype=bool)
    change = np.diag(matrix).copy()
    x = np.zeros(len(matrix), dtype=int)
    for _ in range(budget):
        pick = int(np.argmin(np.where(available, change, np.inf)))
        x[pick] = 1
        available[pick] = False
        change += 2 * matrix[:, pick]
    return x


def _scores(x, r, s, valid, graph, distance):
    result = localization_error_rate_with_topo(
        x, r, s, dist_junc=distance,
        demand_junc=graph[6]["base_demand"].to_numpy(float)[graph[7]],
        valid_scenarios=valid, return_errors=False,
    )
    names = {"SR": "success_rate", "MRR": "mrr", "TE": "mean_topo_error",
             "ETE": "mean_expected_topo_error", "valid_cases": "valid_scenario_count"}
    return {key: result[value] for key, value in names.items()}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _layout(path, ids):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as bundle:
            values = dict(zip(map(str, bundle["junction_node_ids"]), map(int, bundle["x_best_junction"])))
    else:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        values = {row["node_id"]: int(row["selected"]) for row in rows}
        if len(values) != len(rows):
            raise ValueError("Layout CSV contains duplicate IDs.")
    if set(values) != set(ids) or not set(values.values()) <= {0, 1} or not any(values.values()):
        raise ValueError("A layout must supply one binary selection for every candidate node.")
    return np.array([values[node] for node in ids])


def _scenarios(path):
    with np.load(path, allow_pickle=False) as record:
        if "pair_indices_kept" not in record:
            raise ValueError("Provide residual files with labeled leak-demand pairs.")
        return record["pair_indices_kept"].tolist(), record["q_levels"].tolist()


def _evaluate(stage, args, profile, net, inp, nodes, h, rs, out, budget):
    graph = _graph(inp, nodes)
    ids = list(map(str, graph[8]))
    distance = build_junction_hop_dist_from_edges(
        N_all=len(graph[3]), edges_idx=graph[5], junction_idx=graph[7],
        include_reservoir_in_paths=True, unreachable_penalty=len(ids))
    nominal = load_residual_assets(rs).aligned(ids)
    if stage == "demand-shift":
        shifted_path = args.shifted_assets_dir / f"{net}_RS.npz"
        if args.demand_multiplier is not None:
            from src.hydraulics.residual_generator import generate_RS_from_inp
            _, levels = _scenarios(rs)
            generate_RS_from_inp(str(inp), str(shifted_path), node_features_dir=str(nodes.parent),
                                 demand_multiplier=args.demand_multiplier, fixed_q_levels=levels)
        shifted = load_residual_assets(shifted_path).aligned(ids)
        if _scenarios(rs) != _scenarios(shifted_path):
            raise ValueError("Nominal and shifted files must use the same leak-demand pairs and magnitudes.")
        x = _layout(args.layout, ids)
        shared = nominal.valid_scenarios & shifted.valid_scenarios
        cases = {"nominal": (nominal.R, nominal.S), "frozen": (shifted.R, nominal.S),
                 "matched": (shifted.R, shifted.S)}
        _write(out / f"{net}.json", {tag: _scores(x, r, s, shared, graph, distance)
                                      for tag, (r, s) in cases.items()})
        return
    if not 0 < budget <= len(ids):
        raise ValueError("Sensor count exceeds the number of candidate nodes.")
    H = load_H_for_nodes(str(h), ids)
    if H.shape != (len(ids), len(ids)) or not np.isfinite(H).all():
        raise ValueError("The controlled comparison requires complete finite H for all candidate locations.")
    edges, _, _ = build_junction_edge_list_from_full_edges(
        edges_idx_full=undirected_unique_edges(graph[5], remove_self=True),
        junction_idx_full=graph[7], N_full=len(graph[3]))
    it = rank_sensors(H.T, ids, budget, ids, bins=profile["information"]["bins"])
    layouts = {"IT": np.isin(np.arange(len(ids)), it["selected_indices"]).astype(int)}
    for criterion in ("response", "mvc"):
        matrices, _ = build_Q_total(
            N=len(ids), K_budget=budget, H=H, edges_for_mvc=edges, **profile[criterion])
        layouts[criterion] = _forward_qubo(matrices["Q_total"], budget)
    results = {name: {"nodes": [ids[i] for i in np.flatnonzero(x)],
                      **_scores(x, nominal.R, nominal.S, nominal.valid_scenarios, graph, distance)}
               for name, x in layouts.items()}
    _write(out / f"{net}_forward.json", results)


def run_benchmark(stage, args, profile, net, inp, nodes, h, rs, out, budget, seeds):
    if stage in ("objective", "demand-shift"):
        _evaluate(stage, args, profile, net, inp, nodes, h, rs, out, budget)
    if stage == "demand-shift":
        return

    from src.optimization.runner import run_multiple_budgets
    common = dict(budgets=[budget], nodes_csv=str(nodes), inp_path=str(inp), H_path=str(h),
                  rs_asset_path=str(rs), seeds=seeds, cfg_list=profile["optimizers"], include_random=False)
    if stage == "ablation":
        from src.experiments.ablation import VARIANTS, _variant_cfg
        for variant in VARIANTS:
            values = dict(common, x_mode=variant["x_mode"], route_tag=variant["variant"],
                          cfg_list=_variant_cfg(variant, profile["optimizers"]))
            criterion = "response" if variant["objective"] == "H-response" else "mvc"
            run_multiple_budgets(**values, methods=[METHODS["HIGNO"]],
                                 out_csv=str(out / f"{net}_{variant['variant']}.csv"), **profile[criterion])
        return
    for criterion in ("response", "mvc") if stage == "objective" else ("response",):
        selected = ["HIGNO"] if stage == "objective" else (args.methods or list(METHODS))
        run_multiple_budgets(**common, out_csv=str(out / f"{net}_{criterion}.csv"),
                             methods=[METHODS[name] for name in selected],
                             route_tag=criterion, **profile[criterion])
