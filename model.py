import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import RGATConv


# ---------------------------------------------------------------------------
# Input adapters: PyHealth task sample -> our internal dict
# ---------------------------------------------------------------------------

class _Tokenizer:
    def __init__(self, vocab: dict[str, int], pad_id: int = 0, label_tokenizer=None, label_size: int = 0, max_token_len: int | None = None):
        self.vocab = vocab
        self.pad_id = pad_id
        self.label_tokenizer = label_tokenizer 
        self.label_size = label_size
        self.max_token_len = max_token_len

    def encode(self, codes: list[str]) -> list[int]:
        return [self.vocab[c] for c in codes if c in self.vocab]


def _pad(seqs: list[list[int]], pad_id: int, max_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if not seqs:
        return torch.zeros(0, 0, dtype=torch.long), torch.zeros(0, 0, dtype=torch.bool)
    if max_len is not None:
        seqs = [s[-max_len:] if len(s) > max_len else s for s in seqs]

    T = max(1, max(len(s) for s in seqs))
    out = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        if not s:
            continue
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = True

    return out, mask


def adapt_drug_rec(batch: dict, tokenizer: _Tokenizer) -> dict:
    cond = batch["conditions"]
    proc = batch["procedures"]
    drug_hist = batch["drugs_hist"]
    seqs: list[list[int]] = []
    for cseq, pseq, dseq in zip(cond, proc, drug_hist):
        flat: list[int] = []
        for v in cseq:
            flat.extend(tokenizer.encode(v))
        for v in pseq:
            flat.extend(tokenizer.encode(v))
        for v in dseq:
            flat.extend(tokenizer.encode(v))
        seqs.append(flat)
    tokens, mask = _pad(seqs, tokenizer.pad_id, max_len=tokenizer.max_token_len)
    drugs = batch["drugs"]
    B = len(drugs)
    labels = torch.zeros(B, tokenizer.label_size, dtype=torch.float)
    lt = tokenizer.label_tokenizer
    for i, dlist in enumerate(drugs):
        flat: list[str] = []
        for x in dlist:
            if isinstance(x, str):
                flat.append(x)
            else:
                flat.extend(x)
        if not flat:
            continue
        ids = lt.convert_tokens_to_indices(flat)
        for j in ids:
            if 0 <= j < tokenizer.label_size:
                labels[i, j] = 1.0

    return {"tokens": tokens, "mask": mask, "labels": labels}


def adapt_binary(batch: dict, tokenizer: _Tokenizer) -> dict:
    cond = batch["conditions"]
    proc = batch["procedures"]
    seqs: list[list[int]] = []
    for cseq, pseq in zip(cond, proc):
        flat: list[int] = []
        for v in cseq:
            flat.extend(tokenizer.encode(v))
        for v in pseq:
            flat.extend(tokenizer.encode(v))
        seqs.append(flat)
    tokens, mask = _pad(seqs, tokenizer.pad_id, max_len=tokenizer.max_token_len)
    labels = torch.tensor(batch["label"], dtype=torch.float).view(-1)

    return {"tokens": tokens, "mask": mask, "labels": labels}


def make_adapter(task_name: str):
    if task_name == "drug_rec":
        return adapt_drug_rec
    if task_name in ("mortality", "readmission"):
        return adapt_binary
    raise SystemExit(f"unknown task: {task_name}")


# ---------------------------------------------------------------------------
# 1. EHR encoder: transformer over the flattened code sequence
# ---------------------------------------------------------------------------

class EHREncoder(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, n_heads: int, dropout: float, pad_id: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # tokens [B, T], mask [B, T] (True = valid)
        B, T = tokens.shape
        x = self.embed(tokens)  # [B, T, d]
        cls = self.cls.expand(B, 1, x.size(-1))
        x = torch.cat([cls, x], dim=1)  # [B, T+1, d]
        cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        m = torch.cat([cls_mask, mask], dim=1)
        h = self.tr(x, src_key_padding_mask=~m)
        h = self.norm(h)
        e_p = h[:, 0]            # [B, d]
        E_p = h[:, 1:]           # [B, T, d]
        return e_p, E_p, mask    # mask passed through for downstream attention


# ---------------------------------------------------------------------------
# 2. Subgraph builder: BFS r-hop + PPR prune
# ---------------------------------------------------------------------------

class SubgraphBuilder:
    def __init__(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        num_nodes: int,
        r_hop: int,
        P: int,
        use_ppr: bool,
        ppr_degree_penalty: float = 0.0,
    ):
        self.num_nodes = num_nodes
        self.r_hop = r_hop
        self.P = P
        self.use_ppr = use_ppr
        self.ppr_degree_penalty = float(ppr_degree_penalty)
        self.adj: list[list[int]] = [[] for _ in range(num_nodes)]
        self.in_adj: list[list[int]] = [[] for _ in range(num_nodes)]
        self.typed_edges: dict[tuple[int, int], int] = {}
        ei = edge_index.cpu().numpy()
        et = edge_type.cpu().numpy()
        n_kept = 0
        for i in range(ei.shape[1]):
            h, t, r = int(ei[0, i]), int(ei[1, i]), int(et[i])
            self.adj[h].append(t)
            self.in_adj[t].append(h)
            self.typed_edges[(h, t)] = r
            n_kept += 1
        self._n_edges_kept = n_kept
        # NetworkX graph for PPR (built once from typed_edges; treat as undirected for PPR)
        self.G_nx = nx.DiGraph()
        for (h, t) in self.typed_edges:
            self.G_nx.add_edge(h, t)

    def _bfs_expand(self, seed_set: set[int]) -> set[int]:
        frontier = set(seed_set)
        visited = set(seed_set)
        for _ in range(self.r_hop):
            new_frontier: set[int] = set()
            for n in frontier:
                for m in self.adj[n]:
                    if m not in visited:
                        new_frontier.add(m)
                        visited.add(m)
            frontier = new_frontier
            if not frontier:
                break
        return visited

    def _ppr_prune(self, nodes: set[int], personalization: dict[int, float]) -> list[int]:
        if not self.use_ppr:
            ranked = sorted(
                nodes,
                key=lambda n: -(
                    sum(1 for m in self.adj[n] if m in nodes)
                    + sum(1 for m in self.in_adj[n] if m in nodes)
                ),
            )
            return ranked[: self.P]
        sub = self.G_nx.subgraph(nodes).copy()
        if sub.number_of_nodes() == 0:
            return list(nodes)[: self.P]

        try:
            pr = nx.pagerank(sub, alpha=0.85, personalization=personalization, max_iter=50, tol=1e-4)
        except nx.PowerIterationFailedConvergence:
            pr = {n: personalization.get(n, 0.0) for n in sub.nodes}

        if self.ppr_degree_penalty > 0.0:
            pen = self.ppr_degree_penalty
            ranked = sorted(
                pr.items(),
                key=lambda kv: -(kv[1] / max(sub.degree(kv[0]), 1) ** pen),
            )
        else:
            ranked = sorted(pr.items(), key=lambda x: -x[1])
        return [n for n, _ in ranked[: self.P]]

    def build(self, seeds: torch.Tensor, alpha: torch.Tensor, Z: torch.Tensor) -> list[Data]:
        B, _, A = seeds.shape
        seeds_cpu = seeds.detach().cpu().numpy()
        alpha_cpu = alpha.detach().cpu().numpy()
        out: list[Data] = []
        for b in range(B):
            agg: dict[int, float] = {}
            for j in range(A):
                mass = float(alpha_cpu[b, 0, j])
                if mass <= 0.0:
                    continue
                n = int(seeds_cpu[b, 0, j])
                agg[n] = agg.get(n, 0.0) + mass
            seed_set = set(agg.keys())
            visited = self._bfs_expand(seed_set)
            # Personalization mass goes only to seeds; non-seeds get 0
            keep = self._ppr_prune(visited, agg)
            keep = list(dict.fromkeys(keep))  # de-dupe, preserve order
            id2local = {n: i for i, n in enumerate(keep)}
            # Induced edges
            local_h, local_t, local_r = [], [], []
            for (h, t), r in self.typed_edges.items():
                if h in id2local and t in id2local:
                    local_h.append(id2local[h])
                    local_t.append(id2local[t])
                    local_r.append(r)
            edge_index = torch.tensor([local_h, local_t], dtype=torch.long) if local_h else torch.zeros(2, 0, dtype=torch.long)
            edge_type = torch.tensor(local_r, dtype=torch.long) if local_r else torch.zeros(0, dtype=torch.long)
            node_idx = torch.tensor(keep, dtype=torch.long, device=Z.device)
            x = Z[node_idx]
            seed_alpha = torch.tensor([agg.get(n, 0.0) for n in keep], dtype=torch.float, device=Z.device)
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_type=edge_type,
                seed_alpha=seed_alpha,
                num_nodes=len(keep),
            )
            out.append(data)
        return out


# ---------------------------------------------------------------------------
# 3. Propagation GNN: relation-aware GAT
# ---------------------------------------------------------------------------

class PropagationGNN(nn.Module):
    def __init__(self, d: int, num_relations: int, n_layers: int, n_heads: int, dropout: float):
        super().__init__()
        self.alpha_proj = nn.Linear(1, d)  # project the per-node anchor mass scalar
        layers = []
        for i in range(n_layers):
            layers.append(RGATConv(d, d // n_heads, num_relations=num_relations, heads=n_heads, dropout=dropout))
        self.layers = nn.ModuleList(layers)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])

    def forward(self, batch: Batch) -> torch.Tensor:
        h = batch.x + self.alpha_proj(batch.seed_alpha.view(-1, 1))
        for layer, norm in zip(self.layers, self.norms):
            h_new = layer(h, batch.edge_index, batch.edge_type)
            h_new = F.gelu(h_new)
            h = norm(h + h_new)
        return h


# ---------------------------------------------------------------------------
# 4. Fusion: cross-attention from e_p over the propagated nodes
# ---------------------------------------------------------------------------

class Fusion(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, e_p: torch.Tensor, H_p: torch.Tensor, kv_mask: torch.Tensor) -> torch.Tensor:
        # e_p [B, d], H_p [B, P_max, d], kv_mask [B, P_max] (True = valid)
        q = e_p.unsqueeze(1)
        out, _ = self.attn(q, H_p, H_p, key_padding_mask=~kv_mask, need_weights=False)
        x = self.ln1(q + out).squeeze(1)
        x = self.ln2(x + self.ffn(x))
        return x


# ---------------------------------------------------------------------------
# 5. Predictor heads + per-task loss
# ---------------------------------------------------------------------------

class _MLPHead(nn.Module):
    def __init__(self, d: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_head(task_name: str, d: int, drug_vocab_size: int, dropout: float) -> nn.Module:
    if task_name == "drug_rec":
        return _MLPHead(d, drug_vocab_size, dropout)
    if task_name in ("mortality", "readmission"):
        return _MLPHead(d, 1, dropout)
    raise SystemExit(f"unknown task: {task_name}")


def task_loss(logits: torch.Tensor, labels: torch.Tensor, task_name: str) -> torch.Tensor:
    if task_name == "drug_rec":
        return F.binary_cross_entropy_with_logits(logits, labels)
    
    labels_flat = labels.view(-1)
    logits_flat = logits.view(-1)
    # Class-weighted BCE for binary tasks (mortality / readmission)
    n_pos = labels_flat.sum().clamp(min=1)
    n_neg = (1 - labels_flat).sum().clamp(min=1)
    pos_weight = n_neg / n_pos
    return F.binary_cross_entropy_with_logits(logits_flat, labels_flat, pos_weight=pos_weight)


# ---------------------------------------------------------------------------
# 6. Top-level wrapper
# ---------------------------------------------------------------------------

class KGEHRModel(nn.Module):
    def __init__(
        self,
        cfg,
        vocab_size: int,
        drug_vocab_size: int,
        Z: np.ndarray | None,
        edge_index: torch.Tensor | None,
        edge_type: torch.Tensor | None,
        num_relations: int,
        token_to_node: torch.Tensor | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.task_name = cfg.task.name
        self.no_kg = bool(getattr(getattr(cfg, "ablation", object()), "no_kg", False))
        self.anchor_total_patients = 0
        self.anchor_empty_patients = 0

        d = cfg.model.d
        self.encoder = EHREncoder(
            vocab_size, d, cfg.model.ehr_layers, cfg.model.ehr_heads, cfg.model.dropout
        )

        if not self.no_kg:
            assert Z is not None and edge_index is not None and edge_type is not None
            Z_tensor = torch.from_numpy(Z)
            self.register_buffer("Z", Z_tensor, persistent=False)
            if token_to_node is None:
                token_to_node = torch.full((vocab_size,), -1, dtype=torch.long)
            self.register_buffer("token_to_node", token_to_node.long(), persistent=False)
            self.subgraph = SubgraphBuilder(
                edge_index,
                edge_type,
                num_nodes=Z.shape[0],
                r_hop=cfg.model.r_hop,
                P=cfg.model.P_prune,
                use_ppr=not bool(getattr(getattr(cfg, "ablation", object()), "no_ppr_pruning", False)),
                ppr_degree_penalty=getattr(cfg.model, "ppr_degree_penalty", 0.0),
            )
            self.prop = PropagationGNN(d, num_relations, cfg.model.prop_layers, cfg.model.prop_heads, cfg.model.dropout)
            self.fusion = Fusion(d, cfg.model.fusion_heads, cfg.model.dropout)
            self.anchor_proj = nn.Linear(d, d)
            self.anchor_ln = nn.LayerNorm(d)

        self.head = make_head(self.task_name, d, drug_vocab_size, cfg.model.dropout)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> dict:
        e_p, _, mask = self.encoder(tokens, mask)
        if self.no_kg:
            logits = self.head(e_p)
            return {"logits": logits}

        seeds, alpha = self._anchor_seeds(tokens, mask, e_p)
        z_sel = self.Z[seeds]
        anchor_readout = (alpha.unsqueeze(-1) * z_sel).sum(dim=2).mean(dim=1)
        datas = self.subgraph.build(seeds, alpha, self.Z)
        H_p, kv_mask = self._propagate_and_pad(datas, e_p.device, e_p.size(0), e_p.size(-1))
        x = self.fusion(e_p, H_p, kv_mask)
        residual_weight = float(getattr(self.cfg.model, "anchor_residual_weight", 1.0))
        if residual_weight != 0.0:
            x = self.anchor_ln(x + residual_weight * self.anchor_proj(anchor_readout))
        if not torch.isfinite(x).all():
            raise RuntimeError("anchor seeding produced non-finite fused representation")

        logits = self.head(x)
        return {"logits": logits}

    def _anchor_seeds(self, tokens: torch.Tensor, mask: torch.Tensor, e_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = tokens.size(0)
        anchors: list[torch.Tensor] = []
        for b in range(B):
            tok = tokens[b][mask[b]]
            node_ids = self.token_to_node[tok]
            node_ids = node_ids[node_ids >= 0]
            anchors.append(torch.unique(node_ids, sorted=False))
        self.anchor_total_patients += B
        self.anchor_empty_patients += sum(1 for a in anchors if a.numel() == 0)
        max_anchors = max((int(a.numel()) for a in anchors), default=0)
        width = max(1, max_anchors)
        seeds = tokens.new_zeros(B, 1, width)
        alpha = e_p.new_zeros(B, 1, width)
        q = F.normalize(e_p, dim=-1)
        for b, node_ids in enumerate(anchors):
            if node_ids.numel() == 0:
                continue
            n = int(node_ids.numel())
            seeds[b, 0, :n] = node_ids
            z = self.Z[node_ids].to(e_p.device)
            scores = (q[b].unsqueeze(0) * z).sum(dim=-1) / float(self.cfg.model.anchor_temperature)
            alpha[b, 0, :n] = scores.softmax(dim=-1)
        if not torch.isfinite(alpha).all():
            raise RuntimeError("anchor seeding produced non-finite anchor attention weights")
        return seeds, alpha

    def _propagate_and_pad(self, datas: list[Data], device: torch.device, B: int, d: int) -> tuple[torch.Tensor, torch.Tensor]:
        non_empty = [(i, data) for i, data in enumerate(datas) if data.num_nodes > 0]
        sizes = [int(data.num_nodes) for data in datas]
        P_max = max(1, max(sizes, default=0))
        H_p = self.Z.new_zeros(B, P_max, d).to(device)
        kv_mask = torch.zeros(B, P_max, dtype=torch.bool, device=device)
        for b, n in enumerate(sizes):
            if n == 0:
                kv_mask[b, 0] = True
        if not non_empty:
            return H_p, kv_mask
        batch = Batch.from_data_list([data for _, data in non_empty]).to(device)
        H_flat = self.prop(batch)
        H_non_empty, mask_non_empty = self._unbatch_pad(H_flat, batch)
        for local_b, (orig_b, _) in enumerate(non_empty):
            n = H_non_empty.size(1)
            H_p[orig_b, :n] = H_non_empty[local_b]
            kv_mask[orig_b, :n] = mask_non_empty[local_b]
        return H_p, kv_mask

    @staticmethod
    def _unbatch_pad(H_flat: torch.Tensor, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        # batch.batch [N_total] gives per-row patient id; recover [B, P_max, d]
        ptr = batch.ptr  # [B+1]
        B = ptr.size(0) - 1
        sizes = (ptr[1:] - ptr[:-1]).tolist()
        P_max = max(sizes) if sizes else 1
        d = H_flat.size(-1)
        out = H_flat.new_zeros(B, P_max, d)
        mask = torch.zeros(B, P_max, dtype=torch.bool, device=H_flat.device)
        for b in range(B):
            n = sizes[b]
            if n > 0:
                out[b, :n] = H_flat[ptr[b] : ptr[b + 1]]
                mask[b, :n] = True
            else:
                # empty subgraph: keep one zero token so attention is well-defined
                mask[b, 0] = True
        return out, mask
