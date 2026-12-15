import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import normalize

from src.taxonomy import build_taxonomy, path_to_root, route_taxonomy
from src.thresholds import bank_distances, leaf_decision, root_centroid

def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_runtime(artifacts_dir, config_dir):
    art = Path(artifacts_dir)
    cfg = Path(config_dir)
    leaf_space = _load_json(art / "leaf_space.json")
    th = _load_json(art / "thresholds.json")
    classes = leaf_space["classes"]
    class_protos = np.load(art / "class_prototypes.npy")
    return {
        "leaf_space": leaf_space,
        "route_space": _load_json(art / "route_space.json"),
        "classes": classes,
        "thresholds": th,
        "leaf_bank": np.load(art / "class_prototype_bank.npy"),
        "tau_leaf": np.array([th["leaf"]["tau"][c] for c in classes]),
        "class_prototypes": class_protos,
        "root_centroid": root_centroid(class_protos),
        "tau_root": th["root"]["tau"],
        "taxonomy": build_taxonomy(_load_json(cfg / "taxonomy.json")),
        "route_P": np.load(art / "route_prototypes.npy"),
        "route_k": th["route"]["k"],
        "route_alpha": th["route"]["alpha"],
    }

def predict_batch(Z, R, rt):
    tax, classes = rt["taxonomy"], rt["classes"]
    Z = normalize(np.atleast_2d(Z))
    nearest, d1, is_leaf = leaf_decision(bank_distances(Z, rt["leaf_bank"]), rt["tau_leaf"])
    d_root = 1.0 - Z @ rt["root_centroid"]
    is_ood = ~is_leaf & (d_root > rt["tau_root"])
    need_route = ~is_leaf & ~is_ood
    route_node = np.full(len(Z), tax.root_id)
    share = np.full(len(Z), np.nan)
    if need_route.any():
        sims = normalize(np.atleast_2d(R)[need_route]) @ rt["route_P"].T
        route_node[need_route], share[need_route] = route_taxonomy(
            tax, sims, classes, k=rt["route_k"], alpha=rt["route_alpha"]
        )
    records = []
    for i in range(len(Z)):
        leaf_class = classes[int(nearest[i])]
        rec = {
            "distance": float(d1[i]),
            "threshold": float(rt["tau_leaf"][nearest[i]]),
            "nearest_leaf": leaf_class,
            "nearest_leaf_distance": float(d1[i]),
            "route_share": float(share[i]),
        }
        if is_leaf[i]:
            node_id = tax.leaf_of[leaf_class]
            rec.update(prediction=leaf_class, level="leaf")
        elif is_ood[i]:
            node_id = None
            rec.update(
                prediction=tax.out_label,
                level="out_of_domain",
                distance=float(d_root[i]),
                threshold=float(rt["tau_root"]),
            )
        else:
            node_id = int(route_node[i])
            rec.update(
                prediction=tax.nodes[node_id].label,
                level="root" if node_id == tax.root_id else "sub_cluster",
            )
        rec["node_id"] = -1 if node_id is None else int(node_id)
        rec["path"] = [] if node_id is None else path_to_root(tax, node_id)
        records.append(rec)
    return records
