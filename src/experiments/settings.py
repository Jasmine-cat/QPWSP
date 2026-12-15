"""Load separate recorded experiment profiles."""
from pathlib import Path
from types import SimpleNamespace
import copy
import yaml
ROOT = Path(__file__).resolve().parents[2]


def edge_messages_enabled(cfg):
    """Resolve a single boolean, including compatible older profiles."""
    keys = ("edge_messages", "use_physics_injection", "use_physics_gate")
    values = [cfg[key] for key in keys if key in cfg]
    if any(not isinstance(value, bool) for value in values):
        raise ValueError("edge_messages must be a YAML boolean (true or false).")
    if len(set(values)) > 1:
        raise ValueError("Conflicting edge settings. Replace both legacy flags with edge_messages.")
    return values[0] if values else True


def set_edge_messages(cfg, enabled):
    cfg.pop("use_physics_injection", None)
    cfg.pop("use_physics_gate", None)
    cfg["edge_messages"] = enabled


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result

def load_profile(path, _stack=()):
    path = Path(path).resolve()
    if path in _stack:
        raise ValueError("Cyclic profile inheritance")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    return merge(load_profile(path.parent / parent, (*_stack, path)), data) if parent else data

base = load_profile(ROOT / "configs/base.yaml")
ablation = load_profile(ROOT / "configs/ablation.yaml")
budget = load_profile(ROOT / "configs/budget_sensitivity.yaml")
config = SimpleNamespace(cfg_list=base["optimizers"],
                         ablation_response=ablation["ablation_response"], ablation_mvc=ablation["ablation_mvc"],
                         budget_response=budget["budget_response"])
