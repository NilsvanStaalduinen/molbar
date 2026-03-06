"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np
from typing import Dict, Any, Optional

# ----------- basic ops -----------
def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)

def linear(x: np.ndarray, W: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    # W: (out, in), x: (..., in)
    y = x @ W.T
    return y if b is None else y + b

def batch_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, 
               running_mean: np.ndarray, running_var: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    # x: (N, C) or (E, C), weight/bias/running_mean/running_var: (C,)
    # For inference, use running statistics
    xhat = (x - running_mean) / np.sqrt(running_var + eps)
    return xhat * weight + bias

# ----------- one MLP block: Linear -> BatchNorm -> ReLU -> Linear -----------
def mlp_block(x: np.ndarray,
              W1: np.ndarray, b1: np.ndarray, bn1_w: np.ndarray, bn1_b: np.ndarray,
              bn1_mean: np.ndarray, bn1_var: np.ndarray,
              W2: np.ndarray, b2: np.ndarray,
              bn_eps: float) -> np.ndarray:
    x = linear(x, W1, b1)                     # with bias
    x = batch_norm(x, bn1_w, bn1_b, bn1_mean, bn1_var, eps=bn_eps)   # BatchNorm
    x = relu(x)
    x = linear(x, W2, b2)                     # with bias
    return x

# ----------- DMPNN Layer (NumPy) -----------
class DMPNNLayerNumpy:

    def __init__(self, hidden_dim: int, weights: Dict[str, Any], prefix: str, bn_eps: float = 1e-5):
        self.H = hidden_dim
        self.bn_eps = bn_eps

        # edge BatchNorm (now using batch norm for edge attributes too)
        self.edge_bn_w = np.asarray(weights[f"{prefix}.edge_batch_norm.weight"], dtype=np.float32)
        self.edge_bn_b = np.asarray(weights[f"{prefix}.edge_batch_norm.bias"],   dtype=np.float32)
        self.edge_bn_mean = np.asarray(weights[f"{prefix}.edge_batch_norm.running_mean"], dtype=np.float32)
        self.edge_bn_var = np.asarray(weights[f"{prefix}.edge_batch_norm.running_var"], dtype=np.float32)

        # MLP pieces
        # mlp.0.weight : (H, 3H)  [concat x_i, x_j, edge_attr]
        self.W1    = np.asarray(weights[f"{prefix}.mlp.0.weight"], dtype=np.float32)
        self.b1    = np.asarray(weights[f"{prefix}.mlp.0.bias"], dtype=np.float32)
        # mlp.1 is BatchNorm over H
        self.bn1_w = np.asarray(weights[f"{prefix}.mlp.1.weight"],  dtype=np.float32)
        self.bn1_b = np.asarray(weights[f"{prefix}.mlp.1.bias"],    dtype=np.float32)
        self.bn1_mean = np.asarray(weights[f"{prefix}.mlp.1.running_mean"], dtype=np.float32)
        self.bn1_var = np.asarray(weights[f"{prefix}.mlp.1.running_var"], dtype=np.float32)
        # mlp.3.weight : (H, H)
        self.W2    = np.asarray(weights[f"{prefix}.mlp.3.weight"], dtype=np.float32)
        self.b2    = np.asarray(weights[f"{prefix}.mlp.3.bias"], dtype=np.float32)

    def forward(self, x: np.ndarray, edge_index: np.ndarray, edge_attr: np.ndarray) -> np.ndarray:
        # edge BatchNorm
        ea = batch_norm(edge_attr, self.edge_bn_w, self.edge_bn_b, self.edge_bn_mean, self.edge_bn_var, eps=self.bn_eps)

        src, dst = edge_index  # (E,), (E,)
        x_i = x[dst]           # target node features
        x_j = x[src]           # source node features

        edge_in = np.concatenate([x_i, x_j, ea], axis=-1)  # (E, 3H)
        m = mlp_block(edge_in, self.W1, self.b1, self.bn1_w, self.bn1_b, self.bn1_mean, self.bn1_var, self.W2, self.b2, self.bn_eps)  # (E, H)

        out = np.zeros_like(x)  # (N, H)
        np.add.at(out, dst, m)  # sum aggregation onto destinations
        return out

# ----------- Full classifier (NumPy inference) -----------
class DMPNNClassifierNumpy:

    def __init__(self, config: Dict[str, Any], bn_eps: float = 1e-5):
        m = config.get("model")
        if m is None or m.get("type", "dmpnn").lower() != "dmpnn":
            raise ValueError("config['model'] must exist with type='dmpnn'.")

        self.H: int = int(m["hidden_dim"])
        self.Fn: int = int(m["node_feature_dim"])
        self.Fe: int = int(m["edge_feature_dim"])
        self.L : int = int(m["num_conv_layers"])
        self.bn_eps = float(m.get("bn_eps", bn_eps))

        w = m["weights"]

        # Threshold
        self.thr = 0.43 

        # node embedding: Linear -> BatchNorm -> ReLU
        self.ne_W  = np.asarray(w["node_embedding.0.weight"], dtype=np.float32)  # (H, Fn)
        self.ne_b  = np.asarray(w["node_embedding.0.bias"], dtype=np.float32)
        self.ne_bn_w = np.asarray(w["node_embedding.1.weight"], dtype=np.float32)
        self.ne_bn_b = np.asarray(w["node_embedding.1.bias"],   dtype=np.float32)
        self.ne_bn_mean = np.asarray(w["node_embedding.1.running_mean"], dtype=np.float32)
        self.ne_bn_var = np.asarray(w["node_embedding.1.running_var"], dtype=np.float32)

        # edge embedding: Linear -> BatchNorm -> ReLU
        self.ee_W  = np.asarray(w["edge_embedding.0.weight"], dtype=np.float32)  # (H, Fe)
        self.ee_b  = np.asarray(w["edge_embedding.0.bias"], dtype=np.float32)
        self.ee_bn_w = np.asarray(w["edge_embedding.1.weight"], dtype=np.float32)
        self.ee_bn_b = np.asarray(w["edge_embedding.1.bias"],   dtype=np.float32)
        self.ee_bn_mean = np.asarray(w["edge_embedding.1.running_mean"], dtype=np.float32)
        self.ee_bn_var = np.asarray(w["edge_embedding.1.running_var"], dtype=np.float32)

        # conv layers and their post BatchNorms
        self.convs = [DMPNNLayerNumpy(self.H, w, f"convs.{i}", bn_eps=self.bn_eps) for i in range(self.L)]
        self.post_bn_w = [np.asarray(w[f"batch_norms.{i}.weight"], dtype=np.float32) for i in range(self.L)]
        self.post_bn_b = [np.asarray(w[f"batch_norms.{i}.bias"],   dtype=np.float32) for i in range(self.L)]
        self.post_bn_mean = [np.asarray(w[f"batch_norms.{i}.running_mean"], dtype=np.float32) for i in range(self.L)]
        self.post_bn_var = [np.asarray(w[f"batch_norms.{i}.running_var"], dtype=np.float32) for i in range(self.L)]

        # edge predictor: Linear(2H->H) -> BatchNorm -> ReLU -> Linear(H->1)
        self.ep_W1   = np.asarray(w["edge_predictor.0.weight"], dtype=np.float32)  # (H, 2H)
        self.ep_b1   = np.asarray(w["edge_predictor.0.bias"], dtype=np.float32)
        self.ep_bn_w = np.asarray(w["edge_predictor.1.weight"], dtype=np.float32)
        self.ep_bn_b = np.asarray(w["edge_predictor.1.bias"],   dtype=np.float32)
        self.ep_bn_mean = np.asarray(w["edge_predictor.1.running_mean"], dtype=np.float32)
        self.ep_bn_var = np.asarray(w["edge_predictor.1.running_var"], dtype=np.float32)
        self.ep_W2   = np.asarray(w["edge_predictor.3.weight"], dtype=np.float32)  # (1, H)
        self.ep_b2   = np.asarray(w["edge_predictor.3.bias"],   dtype=np.float32)  # (1,)

    # --- blocks ---
    def _node_embed(self, x: np.ndarray) -> np.ndarray:
        x = linear(x, self.ne_W, self.ne_b)
        x = batch_norm(x, self.ne_bn_w, self.ne_bn_b, self.ne_bn_mean, self.ne_bn_var, eps=self.bn_eps)
        return relu(x)

    def _edge_embed(self, ea: np.ndarray) -> np.ndarray:
        ea = linear(ea, self.ee_W, self.ee_b)
        ea = batch_norm(ea, self.ee_bn_w, self.ee_bn_b, self.ee_bn_mean, self.ee_bn_var, eps=self.bn_eps)
        return relu(ea)

    # --- forward ---
    def forward(self, x: np.ndarray, edge_index: np.ndarray, edge_attr: np.ndarray) -> np.ndarray:
        """
        Returns logits per **undirected** edge: shape (E,)
        """
        x = np.asarray(x, dtype=np.float32)              # (N, Fn)
        edge_attr = np.asarray(edge_attr, dtype=np.float32)  # (E, Fe)
        edge_index = np.asarray(edge_index, dtype=np.int64)  # (2, E)

        src, dst = edge_index
        E = edge_index.shape[1]

        # 1) node embedding
        h = self._node_embed(x)  # (N, H)

        # 2) reverse edges + duplicate edge_attr
        rev_edge_index = np.stack([dst, src], axis=0)
        edge_index2 = np.concatenate([edge_index, rev_edge_index], axis=1)  # (2, 2E)
        edge_attr2 = np.concatenate([edge_attr, edge_attr], axis=0)         # (2E, Fe)

        # 3) edge feature embedding to H
        edge_attr2 = self._edge_embed(edge_attr2)  # (2E, H)

        # 4) message passing stacks
        h_cur = h
        for i, conv in enumerate(self.convs):
            h_cur = conv.forward(h_cur, edge_index2, edge_attr2)            # (N, H)
            h_cur = batch_norm(h_cur, self.post_bn_w[i], self.post_bn_b[i], self.post_bn_mean[i], self.post_bn_var[i], eps=self.bn_eps)
            h_cur = relu(h_cur)

        # 5) per-edge logits (directed), then average ij/ji
        src_all, dst_all = edge_index2
        h_src = h_cur[src_all]                      # (2E, H)
        h_dst = h_cur[dst_all]                      # (2E, H)
        edge_pair = np.concatenate([h_src, h_dst], axis=-1)  # (2E, 2H)

        z = linear(edge_pair, self.ep_W1, self.ep_b1)   # with bias
        z = batch_norm(z, self.ep_bn_w, self.ep_bn_b, self.ep_bn_mean, self.ep_bn_var, eps=self.bn_eps)
        z = relu(z)
        logits = linear(z, self.ep_W2, self.ep_b2).squeeze(-1)  # (2E,)

        return 0.5 * (logits[:E] + logits[E:])      # (E,)

    def predict(self, x: np.ndarray, edge_index: np.ndarray, edge_attr: np.ndarray) -> np.ndarray:
        """
        Returns boolean mask (E,) using stored threshold 'thr' in weights.
        """
        logits = self.forward(x, edge_index, edge_attr)
        logits = np.clip(logits, -10, 10) 
        probs  = 1.0 / (1.0 + np.exp(-logits))      # sigmoid
        return (probs > self.thr).astype(np.float32), probs
    
