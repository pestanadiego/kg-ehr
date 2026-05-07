import json
import os
from collections import defaultdict
from itertools import combinations, zip_longest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

from pyhealth.datasets import MIMIC3Dataset, split_by_patient
from pyhealth.tasks import drug_recommendation_mimic3_fn, mortality_prediction_mimic3_fn, readmission_prediction_mimic3_fn

# ---------------------------------------------------------------------------
# 1. Vocabulary + ontology edges
# ---------------------------------------------------------------------------

def _icd9_parents(code: str) -> list[str]:
    code = str(code).replace(".", "").strip()
    if not code:
        return []

    if code[0] in {"E", "V"}: # E and V codes have one-letter prefix
        head, tail = code[0], code[1:]
        return [head + tail[: len(tail) - i - 1] for i in range(len(tail))]
    
    return [code[: len(code) - i - 1] for i in range(len(code))]


def _atc_parents(code: str) -> list[str]:
    code = str(code).strip().upper()
    levels = [1, 3, 4, 5]
    return [code[:lvl] for lvl in levels if lvl < len(code)]


def _build_vocab(codesets: dict[str, set[str]]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for prefix, codes in codesets.items():
        for c in sorted(codes):
            key = f"{prefix}_{c}"
            if key not in vocab:
                vocab[key] = len(vocab)
    return vocab


# ---------------------------------------------------------------------------
# 2. Build the KG from PyHealth's MIMIC3 dataset
# ---------------------------------------------------------------------------

def _as_visit_list(seq) -> list[list[str]]:
    if not seq:
        return []
    if all(isinstance(x, str) for x in seq):
        return [list(seq)]
    return [list(v) for v in seq]


def _gather_codes_and_visits(cfg) -> tuple[dict[str, set[str]], list[dict]]:
    task_fns = {
        "drug_rec": drug_recommendation_mimic3_fn,
        "mortality": mortality_prediction_mimic3_fn,
        "readmission": readmission_prediction_mimic3_fn,
    }
    task_name = getattr(cfg.task, "name", "drug_rec")
    if task_name not in task_fns:
        raise ValueError(f"unknown task for KG construction: {task_name}")

    ds = MIMIC3Dataset(
        root=cfg.pyhealth.mimic_root,
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        code_mapping={"NDC": ("ATC", {"target_kwargs": {"level": 3}})},
        dev=cfg.pyhealth.dev_mode,
        refresh_cache=cfg.pyhealth.refresh_cache,
    )
    sample_ds = ds.set_task(task_fns[task_name])
    train_ds, _, _ = split_by_patient(sample_ds, [0.8, 0.1, 0.1])

    icd_codes: set[str] = set()
    proc_codes: set[str] = set()
    atc_codes: set[str] = set()
    visits: list[dict] = []  # per training admission/window: {icd, proc, atc}

    for sample in train_ds:
        cond_seq = _as_visit_list(sample.get("conditions", []))
        proc_seq = _as_visit_list(sample.get("procedures", []))
        if task_name == "drug_rec":
            drug_seq = _as_visit_list(sample.get("drugs_hist", []))
        else:
            drug_seq = []
        for v_cond, v_proc, v_drug in zip_longest(cond_seq, proc_seq, drug_seq, fillvalue=[]):
            icd_codes.update(v_cond)
            proc_codes.update(v_proc)
            atc_codes.update(v_drug)
            visits.append({"icd": set(v_cond), "proc": set(v_proc), "atc": set(v_drug)})

    codesets = {"ICD9": icd_codes, "PROC": proc_codes, "ATC": atc_codes}
    return codesets, visits


def _ontology_edges(vocab: dict[str, int]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    next_id = max(vocab.values()) + 1
    for key, idx in list(vocab.items()):
        prefix, code = key.split("_", 1)
        if prefix == "ICD9":
            parents = _icd9_parents(code)
        elif prefix == "PROC":
            parents = _icd9_parents(code)  # ICD-9 procedure shares prefix logic
        elif prefix == "ATC":
            parents = _atc_parents(code)
        else:
            continue
        for p in parents:
            pkey = f"{prefix}_{p}"
            if pkey not in vocab:
                vocab[pkey] = next_id
                next_id += 1
            edges.append((vocab[pkey], idx))

    return edges


def _cooccurrence_edges(
    visits: list[dict],
    vocab: dict[str, int],
    threshold: int,
) -> list[tuple[int, int]]:
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    for v in visits:
        ids: list[int] = []
        for prefix, codes in [("ICD9", v["icd"]), ("PROC", v["proc"]), ("ATC", v["atc"])]:
            for c in codes:
                k = f"{prefix}_{c}"
                if k in vocab:
                    ids.append(vocab[k])
        ids_set = sorted(set(ids))
        for a, b in combinations(ids_set, 2):
            pair_counts[(a, b)] += 1

    edges: list[tuple[int, int]] = []
    for (a, b), c in pair_counts.items():
        if c >= threshold:
            edges.append((a, b))
            edges.append((b, a))

    return edges

def _normalize_icd9(code: str) -> str:
    return str(code).replace(".", "").strip().upper()

def _normalize_atc(code: str) -> str:
    return str(code).strip().upper()

def _load_umls_cui_mapping(path: str) -> dict[str, list[str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"UMLS CUI mapping not found: {path}")
    with open(path, "r") as f:
        raw = json.load(f)
    
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        if isinstance(v, list):
            cuis = [str(x) for x in v]
        elif isinstance(v, str):
            cuis = [v]
        else:
            cuis = [str(v)]
        out[k] = cuis

        nk = _normalize_icd9(k)
        if nk != k and nk not in out:
            out[nk] = cuis

    return out


def _resolve_anchor_cuis(
    vocab: dict[str, int],
    icd_map: dict[str, list[str]],
    atc_map: dict[str, list[str]],
) -> tuple[set[str], list[tuple[int, str]]]:
    anchor_cuis: set[str] = set()
    pairs: list[tuple[int, str]] = []
    n_icd_hit = n_icd_miss = 0
    n_proc_hit = n_proc_miss = 0
    n_atc_hit = n_atc_miss = 0

    for key, code_id in vocab.items():
        if "_" not in key:
            continue
        prefix, code = key.split("_", 1)

        if prefix in {"ICD9", "PROC"}:
            cuis = icd_map.get(code) or icd_map.get(_normalize_icd9(code)) or []
            if cuis:
                if prefix == "ICD9":
                    n_icd_hit += 1
                else:
                    n_proc_hit += 1
            else:
                if prefix == "ICD9":
                    n_icd_miss += 1
                else:
                    n_proc_miss += 1
        elif prefix == "ATC":
            cuis = atc_map.get(code) or atc_map.get(_normalize_atc(code)) or []
            if cuis:
                n_atc_hit += 1
            else:
                n_atc_miss += 1
        else:
            continue

        for cui in cuis:
            anchor_cuis.add(cui)
            pairs.append((code_id, cui))

    print(f"[umls] code->CUI coverage: ICD9 dx {n_icd_hit}/{n_icd_hit+n_icd_miss}, "
          f"ICD9 proc {n_proc_hit}/{n_proc_hit+n_proc_miss}, "
          f"ATC {n_atc_hit}/{n_atc_hit+n_atc_miss}")
    print(f"[umls] anchor CUIs (distinct, post-resolution): {len(anchor_cuis):,}")
    return anchor_cuis, pairs


def _parse_umls_relations(
    path: str,
    anchor_cuis: set[str],
    cui_expansion_hops: int,
    max_cui_nodes: int,
    keep_relations: set[str] | None = None,
) -> tuple[set[str], list[tuple[str, str]]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"UMLS relation file not found: {path}")

    adj: dict[str, set[str]] = defaultdict(set)
    n_lines = 0
    n_kept = 0
    rel_counts: dict[str, int] = defaultdict(int)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            n_lines += 1
            if n_lines % 200_000 == 0:
                print(f"[umls] umls.csv scanned {n_lines:,} lines, "
                      f"adjacency has {sum(len(v) for v in adj.values()):,} dir edges")
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            rel = parts[0]
            c1, c2 = parts[1], parts[2]
            if not c1 or not c2 or c1 == c2:
                continue
            if keep_relations is not None and rel not in keep_relations:
                continue
            rel_counts[rel] += 1
            adj[c1].add(c2)
            adj[c2].add(c1)
            n_kept += 1
    print(f"[umls] umls.csv done: {n_lines:,} lines, {n_kept:,} kept (directed) edges, "
          f"{len(adj):,} CUIs in adjacency")
    if keep_relations is None:
        top = sorted(rel_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
        print(f"[umls] top 10 relation types: {top}")

    # BFS from anchors up to cui_expansion_hops
    anchors_in_graph = anchor_cuis & set(adj.keys())
    print(f"[umls] anchors present in relations graph: "
          f"{len(anchors_in_graph):,}/{len(anchor_cuis):,} "
          f"({100*len(anchors_in_graph)/max(1, len(anchor_cuis)):.1f}%)")

    visited: set[str] = set(anchors_in_graph)
    frontier: set[str] = set(anchors_in_graph)
    for hop in range(cui_expansion_hops):
        next_frontier: set[str] = set()
        for c in frontier:
            for nbr in adj.get(c, ()):
                if nbr not in visited:
                    next_frontier.add(nbr)
        new_count = len(next_frontier)
        visited |= next_frontier
        print(f"[umls] BFS hop {hop + 1}: +{new_count:,} new, "
              f"total visited {len(visited):,}")
        if not next_frontier:
            break
        if len(visited) > max_cui_nodes:
            print(f"[umls] BFS exceeded max_cui_nodes={max_cui_nodes:,}, stopping early")
            break
        frontier = next_frontier

    # Cap at max_cui_nodes by keeping anchors + highest-degree non-anchors
    if len(visited) > max_cui_nodes:
        non_anchor = visited - set(anchor_cuis)
        scored = sorted(non_anchor, key=lambda c: len(adj.get(c, ())), reverse=True)
        keep = set(anchor_cuis & set(adj.keys())) | set(
            scored[: max(0, max_cui_nodes - len(anchors_in_graph))]
        )
        dropped = len(visited) - len(keep)
        visited = keep
        print(f"[umls] capped at {max_cui_nodes:,}: kept all in-graph anchors + "
              f"top-degree non-anchors, dropped {dropped:,}")

    # Build the final undirected edge list, restricted to visited
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for c1, neighbors in adj.items():
        if c1 not in visited:
            continue
        for c2 in neighbors:
            if c2 not in visited:
                continue
            pair = (c1, c2) if c1 < c2 else (c2, c1)
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(pair)
    print(f"[umls] final CUI<->CUI undirected edges: {len(edges):,}")
    return visited, edges


def _build_umls_edges(
    vocab: dict[str, int],
    cfg,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    umls_cfg = cfg.kg.umls
    root = umls_cfg.umls_root

    icd_path = os.path.join(root, "icd9_to_umls_cui.json")
    atc_path = os.path.join(root, "atc_to_umls_cui.json")
    rel_path = os.path.join(root, "umls", "umls.csv")

    print(f"[umls] loading CUI mappings from {root}")
    icd_map = _load_umls_cui_mapping(icd_path)
    atc_map = _load_umls_cui_mapping(atc_path)
    print(f"[umls] icd9_to_umls_cui.json: {len(icd_map):,} keys (raw + normalized)")
    print(f"[umls] atc_to_umls_cui.json:  {len(atc_map):,} keys (raw + normalized)")

    anchor_cuis, code_cui_pairs = _resolve_anchor_cuis(vocab, icd_map, atc_map)
    if not anchor_cuis:
        raise RuntimeError(
            "use_umls=true but zero anchor CUIs were resolved from vocab. "
            f"Check that {icd_path} and {atc_path} are correct artifacts and "
            "that the codes in vocab match their key format."
        )

    # BFS-expand via umls.csv up to cui_expansion_hops
    cui_hops = int(getattr(umls_cfg, "cui_expansion_hops", 1))
    if cui_hops > 0:
        keep_rels = getattr(umls_cfg, "keep_relations", None)
        keep_rels_set = set(keep_rels) if keep_rels else None
        all_cuis, cui_pairs = _parse_umls_relations(
            rel_path,
            anchor_cuis,
            cui_hops,
            int(getattr(umls_cfg, "max_cui_nodes", 50_000)),
            keep_rels_set,
        )
    else:
        all_cuis = set(anchor_cuis)
        cui_pairs = []
        print("[umls] cui_expansion_hops=0; only anchor CUIs added, no cui_rel edges")

    cui_nodes = anchor_cuis | all_cuis
    next_id = max(vocab.values()) + 1
    for cui in sorted(cui_nodes):
        cui_key = f"CUI_{cui}"
        if cui_key not in vocab:
            vocab[cui_key] = next_id
            next_id += 1
    print(f"[umls] vocab grew to {len(vocab):,} after adding {len(cui_nodes):,} CUI nodes "
          f"(anchors={len(anchor_cuis):,}, in-graph after BFS={len(all_cuis):,})")

    maps_to_edges: list[tuple[int, int]] = []
    for code_id, cui in code_cui_pairs:
        cui_key = f"CUI_{cui}"
        if cui_key not in vocab:
            continue
        cui_id = vocab[cui_key]
        maps_to_edges.append((code_id, cui_id))
        maps_to_edges.append((cui_id, code_id))
    print(f"[umls] maps_to: emitted {len(maps_to_edges):,} directed edges "
          f"({len(code_cui_pairs):,} unique code->CUI pairs)")

    cui_rel_edges: list[tuple[int, int]] = []
    for c1, c2 in cui_pairs:
        k1 = f"CUI_{c1}"
        k2 = f"CUI_{c2}"
        if k1 not in vocab or k2 not in vocab:
            continue
        i1 = vocab[k1]
        i2 = vocab[k2]
        cui_rel_edges.append((i1, i2))
        cui_rel_edges.append((i2, i1))
    print(f"[umls] cui_rel: emitted {len(cui_rel_edges):,} directed edges")

    return maps_to_edges, cui_rel_edges


# ---------------------------------------------------------------------------
# 4. R-GCN link-prediction pretraining
# ---------------------------------------------------------------------------

class RGCNEncoder(nn.Module):
    def __init__(self, num_nodes: int, num_relations: int, d: int, num_layers: int):
        super().__init__()
        self.x = nn.Parameter(torch.randn(num_nodes, d) * 0.1)
        layers = []
        for i in range(num_layers):
            layers.append(RGCNConv(d, d, num_relations))
        self.layers = nn.ModuleList(layers)

    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        h = self.x
        for i, conv in enumerate(self.layers):
            h_new = conv(h, edge_index, edge_type)
            if i < len(self.layers) - 1:
                h_new = F.relu(h_new)
            h = h_new
        return h


def _distmult_score(h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return (h * R[r] * t).sum(dim=-1)


def _train_rgcn(
    num_nodes: int,
    num_relations: int,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    cfg,
    device: torch.device,
) -> torch.Tensor:
    enc = RGCNEncoder(num_nodes, num_relations, cfg.index_pretrain.d, cfg.index_pretrain.rgcn_layers).to(device)
    R = nn.Parameter(torch.randn(num_relations, cfg.index_pretrain.d, device=device) * 0.1)
    opt = torch.optim.Adam(list(enc.parameters()) + [R], lr=cfg.index_pretrain.lr)
    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)
    n_neg = cfg.index_pretrain.link_prediction_negatives
    n_edges = edge_index.size(1)

    enc.train()
    for ep in range(cfg.index_pretrain.epochs):
        perm = torch.randperm(n_edges, device=device)
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, n_edges, cfg.index_pretrain.batch_size):
            idx = perm[s : s + cfg.index_pretrain.batch_size]
            h_idx = edge_index[0, idx]
            t_idx = edge_index[1, idx]
            r_idx = edge_type[idx]
            # Forward over the full graph each step (small graph, fine on CPU/GPU)
            z = enc(edge_index, edge_type)
            # Positive scores
            pos = _distmult_score(z[h_idx], r_idx, z[t_idx], R)
            # Negative tails
            neg_t = torch.randint(0, num_nodes, (idx.size(0), n_neg), device=device)
            neg = _distmult_score(
                z[h_idx].unsqueeze(1).expand(-1, n_neg, -1).reshape(-1, z.size(1)),
                r_idx.unsqueeze(1).expand(-1, n_neg).reshape(-1),
                z[neg_t.reshape(-1)],
                R,
            ).view(idx.size(0), n_neg)
            labels_pos = torch.ones_like(pos)
            labels_neg = torch.zeros_like(neg)
            loss = F.binary_cross_entropy_with_logits(
                torch.cat([pos, neg.reshape(-1)]),
                torch.cat([labels_pos, labels_neg.reshape(-1)]),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        print(f"[rgcn] epoch {ep + 1}/{cfg.index_pretrain.epochs}  loss={epoch_loss / max(1, n_batches):.4f}")

    enc.eval()
    with torch.no_grad():
        z = enc(edge_index, edge_type)
        z = F.normalize(z, dim=-1)
    return z.detach().cpu()


# ---------------------------------------------------------------------------
# 5. Top-level entry point
# ---------------------------------------------------------------------------

def _ensure_relation(cfg, name: str) -> None:
    """Ensure `name` is in cfg.kg.relation_types; append in place if missing."""
    rels = cfg.kg.relation_types
    if name not in rels:
        rels.append(name)
        print(f"[kg] auto-added relation type '{name}' to cfg.kg.relation_types "
              f"-> {list(rels)}")


def build_and_pretrain_index(cfg) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[kg] gathering codes + training visits via PyHealth ...")
    codesets, visits = _gather_codes_and_visits(cfg)

    print("[kg] building vocabulary + ontology edges ...")
    vocab = _build_vocab(codesets)
    is_a_edges = _ontology_edges(vocab) if cfg.kg.use_icd_hierarchy or cfg.kg.use_atc_hierarchy else []

    print(f"[kg] vocab size after closing under hierarchy: {len(vocab)}")
    print(f"[kg] is_a edges: {len(is_a_edges)}")

    print("[kg] mining co-occurrence edges ...")
    if cfg.kg.use_cooccurrence:
        co_edges = _cooccurrence_edges(
            visits,
            vocab,
            cfg.kg.cooccurrence_threshold,
        )
    else:
        co_edges = []
    print(f"[kg] co_occurs edges: {len(co_edges)}")

    # Optional UMLS cross-ontology extension
    maps_to_edges: list[tuple[int, int]] = []
    cui_rel_edges: list[tuple[int, int]] = []
    if getattr(cfg.kg, "use_umls", False):
        print("[kg] running UMLS cross-ontology extension ...")
        _ensure_relation(cfg, "maps_to")
        if int(getattr(cfg.kg.umls, "cui_expansion_hops", 1)) > 0:
            _ensure_relation(cfg, "cui_rel")
        maps_to_edges, cui_rel_edges = _build_umls_edges(vocab, cfg)
        print(f"[kg] maps_to edges (directed): {len(maps_to_edges)}")
        print(f"[kg] cui_rel edges (directed): {len(cui_rel_edges)}")
    else:
        print("[kg] UMLS extension disabled (cfg.kg.use_umls=False)")

    relation_to_id = {r: i for i, r in enumerate(cfg.kg.relation_types)}
    print(f"[kg] relation_to_id: {relation_to_id}")
    edges_combined: list[tuple[int, int, int]] = []
    if "is_a" in relation_to_id:
        for h, t in is_a_edges:
            edges_combined.append((h, t, relation_to_id["is_a"]))
    if "co_occurs" in relation_to_id:
        for h, t in co_edges:
            edges_combined.append((h, t, relation_to_id["co_occurs"]))
    if "maps_to" in relation_to_id:
        for h, t in maps_to_edges:
            edges_combined.append((h, t, relation_to_id["maps_to"]))
    if "cui_rel" in relation_to_id:
        for h, t in cui_rel_edges:
            edges_combined.append((h, t, relation_to_id["cui_rel"]))

    if not edges_combined:
        raise RuntimeError("no edges produced; check kg config flags")

    edge_index = torch.tensor(
        [[h for h, _, _ in edges_combined], [t for _, t, _ in edges_combined]],
        dtype=torch.long,
    )
    edge_type = torch.tensor([r for _, _, r in edges_combined], dtype=torch.long)

    num_nodes = len(vocab)
    num_relations = len(cfg.kg.relation_types)
    print(f"[kg] final num_nodes={num_nodes}, num_relations={num_relations}, "
          f"num_edges={edge_index.size(1)}")

    # Save raw KG before pretraining (so we can rebuild Z without re-mining if needed)
    torch.save(
        {
            "vocab": vocab,
            "edge_index": edge_index,
            "edge_type": edge_type,
            "num_nodes": num_nodes,
            "num_relations": num_relations,
            "relation_types": list(cfg.kg.relation_types),
            "task_name": cfg.task.name,
            "use_umls": bool(getattr(cfg.kg, "use_umls", False)),
        },
        cfg.paths.kg_file,
    )
    print(f"[kg] saved KG to {cfg.paths.kg_file}")

    print("[kg] pretraining R-GCN by link prediction ...")
    Z = _train_rgcn(num_nodes, num_relations, edge_index, edge_type, cfg, device)
    print(f"[kg] Z shape: {tuple(Z.shape)}")

    Z_np = Z.numpy().astype(np.float32)
    torch.save(
        {
            "Z": Z_np,
            "vocab": vocab,
            "edge_index": edge_index,
            "edge_type": edge_type,
            "num_nodes": num_nodes,
            "num_relations": num_relations,
            "relation_types": list(cfg.kg.relation_types),
            "task_name": cfg.task.name,
            "use_umls": bool(getattr(cfg.kg, "use_umls", False)),
        },
        cfg.paths.index_file,
    )
    
    print(f"[kg] wrote frozen Z + metadata to {cfg.paths.index_file}")
