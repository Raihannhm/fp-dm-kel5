from types import SimpleNamespace

import networkx as nx
import numpy as np

def build_taxonomy(tax_cfg):
    vs_label = tax_cfg["label_vertebrate_status"]
    entries = sorted(tax_cfg["classes"].items())
    nodes, child_of = [], {}

    def add_node(parent, label, level, members):
        node = SimpleNamespace(
            node_id=len(nodes),
            label=label,
            level=level,
            parent_id=parent,
            depth=0 if parent is None else nodes[parent].depth + 1,
            member_classes=members,
            children_ids=[],
        )
        nodes.append(node)
        if parent is not None:
            nodes[parent].children_ids.append(node.node_id)
        return node.node_id

    def child(parent, label, level):
        if (parent, label) not in child_of:
            child_of[(parent, label)] = add_node(parent, label, level, [])
        return child_of[(parent, label)]

    add_node(None, tax_cfg.get("root_label", "Hewan"), "root", [c for c, _ in entries])
    leaf_of = {}
    for cls, info in entries:
        parent = child(0, vs_label[info["vertebrate_status"]], "vertebrate_status")
        parent = child(parent, info["coarse_group"], "coarse_group")
        if info["subgroup"] != info["coarse_group"]:
            parent = child(parent, info["subgroup"], "subgroup")
        leaf_of[cls] = add_node(parent, cls, "leaf", [cls])
        while parent != 0:
            nodes[parent].member_classes.append(cls)
            parent = nodes[parent].parent_id

    graph = nx.Graph([(n.parent_id, n.node_id) for n in nodes if n.parent_id is not None])
    graph.add_edge("OOD", 0)
    node_of_label = {n.label: n.node_id for n in nodes if n.level != "leaf"}
    assert len(node_of_label) == sum(n.level != "leaf" for n in nodes), "label internal harus unik"
    return SimpleNamespace(
        nodes=nodes,
        graph=graph,
        root_id=0,
        height=max(n.depth for n in nodes),
        classes=[c for c, _ in entries],
        out_label=tax_cfg.get("out_of_domain_label", "Non-Hewan"),
        leaf_of=leaf_of,
        node_of_label=node_of_label,
        route_labels={
            c: (e["subgroup"], e["coarse_group"], vs_label[e["vertebrate_status"]])
            for c, e in entries
        },
    )

def path_to_root(tax, node_id):
    return [int(x) for x in nx.shortest_path(tax.graph, int(node_id), tax.root_id)]

def route_taxonomy(tax, sims, known_classes, k=5, alpha=0.6):
    sims = np.atleast_2d(np.asarray(sims, dtype=np.float64))
    top = np.argsort(-sims, axis=1)[:, :min(k, sims.shape[1])]
    nodes = np.full(len(sims), tax.root_id, dtype=int)
    shares = np.full(len(sims), np.nan)
    for i, neighbors in enumerate(top):
        weights = np.maximum(sims[i, neighbors], 0.0) + 1e-9
        weights = weights / weights.sum()
        for level in range(3):
            votes = {}
            for j, w in zip(neighbors, weights):
                label = tax.route_labels[known_classes[j]][level]
                votes[label] = votes.get(label, 0.0) + w
            label, share = max(votes.items(), key=lambda kv: kv[1])
            if share >= alpha:
                nodes[i], shares[i] = tax.node_of_label[label], share
                break
    return nodes, shares
