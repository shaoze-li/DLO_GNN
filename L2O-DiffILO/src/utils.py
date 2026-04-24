import pyscipopt as scip
import torch
import os
import random
import numpy as np
import ecole

def set_seed(seed):
    """
    Set the random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def set_cpu_num(cpu_num):
    """
    Set the number of used cpu kernals.
    """
    os.environ['OMP_NUM_THREADS'] = str(cpu_num)
    os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
    os.environ['MKL_NUM_THREADS'] = str(cpu_num)
    os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
    os.environ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
    torch.set_num_threads(cpu_num)


def instance_to_tensor(file_path):
    instance = ecole.scip.Model.from_file(file_path)
    obs = ecole.observation.MilpBipartite().extract(instance, True)
    b = torch.FloatTensor(obs.constraint_features)
    A_i = torch.LongTensor(np.array(obs.edge_features.indices, dtype=int))
    A_e = torch.FloatTensor(obs.edge_features.values.reshape(-1))
    c = torch.FloatTensor(obs.variable_features[:,0].reshape(-1,1))
    A = torch.sparse.FloatTensor(A_i, A_e).to_dense()
    
    return A, b, c

def instance2graph(path):
    model = ecole.scip.Model.from_file(path)
    obs = ecole.observation.MilpBipartite().extract(model, True)
    constraint_features = obs.constraint_features
    edge_indices = np.array(obs.edge_features.indices, dtype=int)
    edge_features = obs.edge_features.values.reshape((-1,1))
    variable_features = obs.variable_features
    graph = [constraint_features, edge_indices, edge_features, variable_features]

    return graph


def gumbel_sample(logits: torch.Tensor, N: int, tau: float=1.0):
    """
    Gumbel-Softmax reparameterization for sampling binary solutions (Section 3.2, Lemma 1).

    Given logits τ(x̂) = log(x̂/(1-x̂)) from the GNN, sample N binary vectors
    using the relaxed Bernoulli distribution ξ(x̂; ε) (Theorem 4).
    The 'hard=True' option returns one-hot (binary) samples while allowing
    gradient flow through the soft approximation (straight-through estimator).

    Args:
        logits: GNN output logits of shape [n_vars], representing τ(x̂_i)
        N: number of solutions to sample (K in Eq. 7)
        tau: temperature parameter (τ=1.0 used in DiffILO)
    Returns:
        Binary samples of shape [N, n_vars]
    """
    logits = logits.reshape(-1, 1)
    logits = logits.repeat(N, 1, 1)
    # Construct 2-class logits [log(1-x̂), log(x̂)] for Gumbel-Softmax
    logits = torch.cat([torch.zeros_like(logits), logits], dim=-1)
    return torch.nn.functional.gumbel_softmax(logits, tau=tau, hard=True)[:,:,1]