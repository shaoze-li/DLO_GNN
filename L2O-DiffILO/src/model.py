"""
DiffILO Model: GNN-based predictor for Integer Linear Programming (ILP).

This module implements the core GNN predictor f_θ from the DiffILO framework
(Geng et al., ICLR 2025). The model takes an ILP instance represented as a
bipartite graph G = (V ∪ W, E) — where V is the set of variables, W is the
set of constraints, and E corresponds to non-zero coefficients — and outputs
logits for each variable's Bernoulli probability x̂_i (Section 3.3, Appendix B.2).

The predicted probabilities x̂ = σ(f_θ(G)) are used to:
  - During training: compute the differentiable merit function F_μ(x̂) (Eq. P4)
  - During inference: sample heuristic solutions via Gumbel-Softmax (Section 3.2)
"""

import os

import torch
import torch_geometric
from torch_geometric.nn import MessagePassing, GraphNorm
import gzip
import pickle
import numpy as np
import time
from omegaconf import DictConfig
import torch.nn as nn

class GNNPredictor(nn.Module):
    """
    GNN predictor f_θ for DiffILO (Section 3.3, Appendix B.2).

    Architecture: Bipartite GNN with alternating message passing between
    variable nodes (V) and constraint nodes (W), followed by an MLP output
    layer. Outputs logits (pre-sigmoid) for each variable's Bernoulli
    probability, i.e., x̂ = σ(f_θ(G)) ∈ (0,1)^n.
    """
    def __init__(self, config: DictConfig):
        super().__init__()
        self.embd_size = config.embd_size
        self.depth = config.depth
        # Constraint node features: [mean_coeff, num_nonzero, rhs]
        cons_nfeats = 3
        # Edge features: binary indicator of non-zero coefficient
        edge_nfeats = 1
        # Variable node features: [obj_coeff, mean_coeff, degree, max_coeff, min_coeff]
        var_nfeats = 5

        # Initial embedding layers: project raw features to common dimension (embd_size)
        self.cons_embedding = nn.Sequential(
            nn.BatchNorm1d(cons_nfeats),
            nn.Linear(cons_nfeats, self.embd_size),
            nn.ReLU(),
            nn.Linear(self.embd_size, self.embd_size),
            nn.ReLU(),
        )

        self.edge_embedding = nn.Sequential(
            nn.BatchNorm1d(edge_nfeats),
        )

        self.var_embedding = nn.Sequential(
            nn.BatchNorm1d(var_nfeats),
            nn.Linear(var_nfeats, self.embd_size),
            nn.ReLU(),
            nn.Linear(self.embd_size, self.embd_size),
            nn.ReLU(),
        )

        # Bipartite message passing layers (Section 3.3, Appendix B.2):
        # Each round consists of two half-convolutions:
        #   1) Variable → Constraint (v_to_c): aggregate variable info to update constraints
        #   2) Constraint → Variable (c_to_v): aggregate constraint info to update variables
        self.conv_v_to_c_layers = nn.Sequential()
        self.conv_c_to_v_layers = nn.Sequential()
        self.graph_norm_v_to_c_layers = nn.Sequential()
        self.graph_norm_c_to_v_layers = nn.Sequential()

        for _ in range(self.depth):
            self.conv_v_to_c_layers.append(BipartiteGraphConvolution(config))
            self.graph_norm_v_to_c_layers.append(GraphNorm(self.embd_size))
            self.conv_c_to_v_layers.append(BipartiteGraphConvolution(config))
            self.graph_norm_c_to_v_layers.append(GraphNorm(self.embd_size))

        # Output MLP: maps concatenated variable embeddings from all layers to logits.
        # Concatenation of (depth+1) embeddings captures multi-scale structural information.
        self.output_norm = GraphNorm((self.depth + 1) * self.embd_size)
        self.vars_output_layer = torch.nn.Sequential(
            nn.Linear((self.depth + 1) * self.embd_size, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.cons_output_layer = torch.nn.Sequential(
            nn.Linear((self.depth + 1) * self.embd_size, self.embd_size),
            nn.ReLU(),
            nn.Linear(self.embd_size, 1),
        )

    def forward(self, graph):
        """
        Forward pass: bipartite graph → variable logits.

        The logits are pre-sigmoid values; applying σ(·) gives the predicted
        Bernoulli probabilities x̂ = σ(f_θ(G)) used in the merit function (Eq. P4).
        """
        constraint_features = graph.constraint_features
        edge_indices = graph.edge_index
        edge_features = graph.edge_attr
        variable_features = graph.variable_features

        # Reverse edges for variable→constraint message passing direction
        reversed_edge_indices = torch.stack([edge_indices[1], edge_indices[0]], dim=0)

        # Step 1: Embed raw features to common dimension
        constraint_features = self.cons_embedding(constraint_features)
        edge_features = self.edge_embedding(edge_features)
        variable_features = self.var_embedding(variable_features)

        constraint_features_batch = graph.constraint_features_batch if hasattr(graph, "constraint_features_batch") else None
        variable_features_batch = graph.variable_features_batch if hasattr(graph, "variable_features_batch") else None

        # Step 2: Alternating bipartite message passing (Appendix B.2)
        # Collect intermediate embeddings for skip-connection via concatenation
        vars_outputs = [variable_features]
        cons_outputs = [constraint_features]
        for i in range(self.depth):
            # Variable → Constraint message passing
            constraint_features = self.conv_v_to_c_layers[i](
                variable_features, reversed_edge_indices, edge_features, constraint_features
            )
            # Constraint → Variable message passing
            variable_features = self.conv_c_to_v_layers[i](
                constraint_features, edge_indices, edge_features, variable_features
            )

            # Graph normalization for training stability
            constraint_features = self.graph_norm_v_to_c_layers[i](
                constraint_features, constraint_features_batch)
            variable_features = self.graph_norm_c_to_v_layers[i](
                variable_features, variable_features_batch)

            vars_outputs.append(variable_features)
            cons_outputs.append(constraint_features)

        # Step 3: Concatenate embeddings from all layers and predict logits
        variable_features = torch.cat(vars_outputs, dim=-1)
        vars_out = self.vars_output_layer(variable_features).squeeze(-1)

        return vars_out, None

class BipartiteGraphConvolution(MessagePassing):
    """
    Bipartite graph convolution layer for the variable-constraint bipartite graph.

    Implements one half-round of message passing in the bipartite graph G = (V ∪ W, E).
    Messages are computed from source node features, edge features, and target node
    features, then aggregated via mean pooling and combined with the target's own
    features through a residual-style output MLP (Appendix B.2).

    Message: m_{ij} = MLP([h_i || e_{ij} || h_j])  where || denotes concatenation
    Aggregation: agg_j = mean({m_{ij} : i ∈ N(j)})
    Update: h_j' = MLP([BN(agg_j) || h_j])
    """

    def __init__(self, config):
        super().__init__("mean")  # mean aggregation over neighbor messages
        self.embd_size = config.embd_size

        # Message MLP: transforms [source_feat || edge_feat || target_feat] → message
        self.feature_module_final = nn.Sequential(
            nn.Linear(self.embd_size * 2 + 1, self.embd_size),
            nn.ReLU(),
            nn.Linear(self.embd_size, self.embd_size),
        )

        # Post-aggregation batch normalization
        self.post_conv_module = nn.Sequential(
            nn.BatchNorm1d(self.embd_size)
        )

        # Output MLP: combines aggregated messages with target's own features (residual)
        self.output_module = nn.Sequential(
            nn.Linear(2 * self.embd_size, self.embd_size),
            nn.ReLU(),
            nn.Linear(self.embd_size, self.embd_size),
        )

    def forward(self, left_features, edge_indices, edge_features, right_features):
        """
        Propagate messages from left (source) nodes to right (target) nodes.
        left/right correspond to variable/constraint or vice versa depending
        on the message passing direction.
        """
        output = self.propagate(
            edge_indices,
            size=(left_features.shape[0], right_features.shape[0]),
            node_features=(left_features, right_features),
            edge_features=edge_features,
        )

        # Residual connection: concatenate aggregated messages with original target features
        return self.output_module(
            torch.cat([self.post_conv_module(output), right_features], dim=-1)
        )

    def message(self, node_features_i, node_features_j, edge_features):
        """Compute messages: MLP([target_feat || edge_feat || source_feat])."""
        output = self.feature_module_final(
            torch.cat([node_features_i, edge_features, node_features_j], dim=-1)
        )
        return output

class GraphDataset(torch_geometric.data.Dataset):
    """
    Dataset of ILP instances stored as bipartite graphs.

    Each ILP instance min{c^T x | Ax ≤ b, x ∈ {0,1}^n} (Eq. P1) is stored as:
      - samples/*.pkl: bipartite graph features (constraint_features, edge_indices,
        edge_features, variable_features) for the GNN input
      - tensors/*.pkl: the ILP matrices (A, b, c) for computing the loss function
    """

    def __init__(self, sample_files):
        super().__init__(root=None, transform=None, pre_transform=None)
        self.sample_files = sample_files

    def len(self):
        return len(self.sample_files)

    def process_sample(self, filepath):
        BGFilepath = filepath
        TensorFilepath = filepath.replace("samples", "tensors")
        with open(BGFilepath, "rb") as f:
            graph = pickle.load(f)

        with open(TensorFilepath, "rb") as f:
            Tensors = pickle.load(f)

        return graph, Tensors

    def get(self, index):
        """
        Load a single ILP instance: bipartite graph + ILP matrices (A, b, c).
        """
        BGFilePath = self.sample_files[index]
        TensorFilepath = BGFilePath.replace("samples", "tensors")

        with open(BGFilePath, "rb") as f:
            BG = pickle.load(f)

        with open(TensorFilepath, "rb") as f:
            Tensors = pickle.load(f)

        constraint_features, edge_indices, edge_features, variable_features = BG

        graph = BipartiteNodeData(constraint_features, edge_indices, edge_features, variable_features)
        graph.num_nodes = constraint_features.shape[0] + variable_features.shape[0]

        # Attach ILP standard form matrices: min c^T x  s.t. Ax ≤ b
        graph.A = Tensors[0]
        graph.b = Tensors[1]
        graph.c = Tensors[2]

        return graph

class BipartiteNodeData(torch_geometric.data.Data):
    """
    PyG data object for the ILP bipartite graph G = (V ∪ W, E).

    Stores the bipartite graph representation of an ILP instance:
      - constraint_features: node features for constraint nodes W (shape: [m, 3])
      - variable_features: node features for variable nodes V (shape: [n, 5])
      - edge_index: edges E between constraints and variables (shape: [2, |E|])
      - edge_attr: edge features (coefficient indicators) (shape: [|E|, 1])

    This bipartite representation follows Gasse et al. (2019) and is the standard
    input format for GNN-based ILP methods (Section 3.3, Appendix B.1).
    """

    def __init__(
        self,
        constraint_features=None,
        edge_indices=None,
        edge_features=None,
        variable_features=None,
    ):
        super().__init__()
        self.constraint_features = constraint_features
        self.edge_index = edge_indices
        self.edge_attr = edge_features
        self.variable_features = variable_features

    def __inc__(self, key, value, store, *args, **kwargs):
        """
        Override index increment for batching: constraint and variable nodes
        are in separate partitions of the bipartite graph, so edge indices
        must be incremented by their respective partition sizes.
        """
        if key == "edge_index":
            return torch.tensor(
                [[self.constraint_features.size(0)], [self.variable_features.size(0)]]
            )
        elif key == "candidates":
            return self.variable_features.size(0)
        else:
            return super().__inc__(key, value, *args, **kwargs)