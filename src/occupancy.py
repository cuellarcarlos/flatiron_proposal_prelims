from itertools import product
import numpy as np
from scipy.special import logsumexp

# 16 labeled site configurations
all_states = np.array(list(product([0., 1.], repeat=4)))
n_bound = all_states.sum(axis=1)
n_adj = (all_states * np.roll(all_states, -1, axis=1)).sum(axis=1)
n_opp = all_states[:, 0] * all_states[:, 2] + all_states[:, 1] * all_states[:, 3]
features = np.column_stack([n_bound, n_adj, n_opp])

def rotation_class(n, a):
    # classes are 0, 1, 2 adjacent, 2 opposite, 3, 4 bound sites
    if n < 2:
        return n
    if n == 2 and a == 1:
        return 2
    if n == 2:
        return 3
    return n + 1

current_class = np.array([rotation_class(n, a) for n, a in zip(n_bound, n_adj)]).astype(int)
class_states = [np.flatnonzero(current_class == k) for k in range(6)]
deg = np.array([len(g) for g in class_states])

def pairwise(h, ja, jo):
    # p(s) <-> exp(h N + Ja A + Jo O)
    v = features @ np.array([h, ja, jo])
    return np.exp(v - logsumexp(v))

def spread_class(q):
    # spread each class prob
    return np.asarray(q)[current_class] / deg[current_class]

def no_spread(p):
    return np.bincount(current_class, weights=p, minlength=6)

def show_metrics(q):
    # delta_occ, C, kappa for 6 class probs q
    q = np.asarray(q)
    p = spread_class(q)
    mean = p @ n_bound / 4
    var = p @ (n_bound - 4 * mean)**2

    # no log ratio if 2 ligand class = 0
    if min(q[2], q[3]) > 1e-10:
        delta = np.log(q[2] / (2 * q[3]))
    else:
        delta = np.nan

    C = (var - 4 * mean * (1 - mean)) / 12
    kappa = (q[2] - 2 * q[3]) / 4
    return np.array([delta, C, kappa])

def true_metrics(truth):
    return show_metrics(no_spread(truth_probs[truth]))

def covar_check(V):
    # adj - opp covar then avg over equiv pairs
    adjacent = np.mean([V[0, 1], V[1, 2], V[2, 3], V[3, 0]])
    opposite = np.mean([V[0, 2], V[1, 3]])
    return adjacent - opposite

def hard_counts(states):
    ids = (states.astype(int) @ np.array([8, 4, 2, 1])).astype(int)
    return np.bincount(current_class[ids], minlength=6) / len(ids)

# synth ground truths (probs of the 16 labeled states)
truth_probs = {'independent': pairwise(0, 0, 0),
               'adj': pairwise(-np.log(2), np.log(2), 0),
               'equal coupling': pairwise(-0.9, 0.6, 0.6)}