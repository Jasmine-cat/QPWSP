"""Component switches for V1–V9."""
import copy
from typing import Any, Dict, List

from src.experiments.settings import ROOT, load_profile, set_edge_messages


VARIANTS: List[Dict[str, Any]] = [
    {"variant": "V1", "objective": "H-response", "x_mode": "full", "edge_physics": True, "stagewise": True},
    {"variant": "V2", "objective": "MVC-type", "x_mode": "full", "edge_physics": True, "stagewise": True},
    {"variant": "V3", "objective": "H-response", "x_mode": "ones", "edge_physics": True, "stagewise": True},
    {"variant": "V4", "objective": "H-response", "x_mode": "degree", "edge_physics": True, "stagewise": True},
    {"variant": "V5", "objective": "H-response", "x_mode": "ones+degree", "edge_physics": True, "stagewise": True},
    {"variant": "V6", "objective": "H-response", "x_mode": "full", "edge_physics": False, "stagewise": True},
    {"variant": "V7", "objective": "H-response", "x_mode": "full", "edge_physics": True, "stagewise": False},
    {"variant": "V8", "objective": "MVC-type", "x_mode": "ones+degree", "edge_physics": False, "stagewise": True},
    {"variant": "V9", "objective": "H-response", "x_mode": "ones+degree", "edge_physics": False, "stagewise": True},
]


def _variant_cfg(variant, optimizers=None):
    if optimizers is None:
        optimizers = load_profile(ROOT / "configs/base.yaml")["optimizers"]
    cfg_list = copy.deepcopy(optimizers)
    cfg = next(item["cfg"] for item in cfg_list if item["method"] == "A0_gnn")
    set_edge_messages(cfg, variant["edge_physics"])
    cfg["use_stagewise_ste"] = variant["stagewise"]
    return cfg_list
