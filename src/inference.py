import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .occupancy import all_states, class_states, deg

# projects onto the 3 symmetry modes of the c4 tetramer
u0 = np.ones(4) / 2
u1 = np.array([[1, 0, -1, 0], [0, 1, 0, -1]]) / np.sqrt(2)
u2 = np.array([1, -1, 1, -1]) / 2
projectors = {'independent': np.zeros((4, 4)),
              'uniform': np.outer(u0, u0),
              'first harmonic': u1.T @ u1,
              'alternating': np.outer(u2, u2)}
modes = ['independent', 'uniform', 'first harmonic', 'alternating']

def noise_cov(mode, extra_sd):
    # unit indep noise + shared noise in one symmetry mode
    P = projectors[mode]
    tr = np.trace(P)
    if tr == 0:
        return np.eye(4)
    return np.eye(4) + 4 * extra_sd**2 * P / tr

def draw_states(rng, p, n):
    return all_states[rng.choice(16, n, p=p)]

def draw_scores(rng, states, mu, cov):
    # y = mu (2s - 1) + noise
    noise = rng.multivariate_normal(np.zeros(4), cov, len(states))
    return mu * (2 * states - 1) + noise

def cal_states(rng, n):
    # ideal endpoint controls, all-pi (0000) or all-lpa (1111)
    return all_states[rng.choice([0, 15], n)]

def calibrate(y, s):
    # offset b, amp mu and noise covar from particles w known state
    x = 2 * s - 1
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    mu = (xc * yc).sum() / (xc * xc).sum()
    b = y.mean(axis=0) - mu * x.mean(axis=0)
    cov = np.cov((y - b - mu * x).T, ddof=1) + 1e-7 * np.eye(4)  # tiny ridge, keeps it invertible
    return b, mu, cov

def score_ll(y, b, mu, cov):
    # gauss log likelihood of each particle E 16 states
    inv = np.linalg.inv(cov)
    m = mu * (2 * all_states - 1)
    return (y - b) @ inv @ m.T - 0.5 * np.einsum('si,ij,sj->s', m, inv, m)

def orbit_ll(ll):
    # avg likelihood over the labeled states of each class
    columns = [logsumexp(ll[:, g], axis=1) - np.log(len(g)) for g in class_states]
    return np.column_stack(columns)

def sum_minus_one(q):
    return q.sum() - 1

def sum_grad(q):
    return np.ones(6)

def fit_pops(ll):
    # max likelihood pops of the 6 classes
    # returns pops, kkt check passed?, on the boundary?, kkt residual
    L = orbit_ll(ll)
    # per-row constants dont change the fit
    W = np.exp(L - L.max(axis=1, keepdims=True))
    W = np.maximum(W, np.finfo(float).tiny)

    def objective(q):
        z = np.maximum(W @ q, np.finfo(float).tiny)
        value = -np.log(z).mean()
        grad = -(W.T @ (1 / z)) / len(W)
        return 100 * value, 100 * grad

    def kkt(q):
        grad = objective(q)[1] / 100
        active = q > 1e-8
        inside = np.max(np.abs(grad[active] + 1), initial=0)
        boundary = np.max(np.maximum(-grad[~active] - 1, 0), initial=0)
        return max(inside, boundary)

    # pops sum to 1
    constraint = {'type': 'eq', 'fun': sum_minus_one, 'jac': sum_grad}
    res = minimize(objective, deg / 16, jac=True, method='SLSQP',
                   bounds=[(0, 1)] * 6, constraints=constraint,
                   options={'maxiter': 500, 'ftol': 1e-12})  # tight tol, fits are cheap
    q = np.maximum(res.x, 0)
    q /= q.sum()
    resid = kkt(q)

    # retry if the optimality check fails
    if resid > 2e-6:
        retry = minimize(objective, q, jac=True, method='SLSQP',
                         bounds=[(0, 1)] * 6, constraints=constraint,
                         options={'maxiter': 800, 'ftol': 1e-14})
        cand = np.maximum(retry.x, 0)
        cand /= cand.sum()
        if kkt(cand) < resid:
            q = cand
            resid = kkt(cand)

    ok = bool(resid <= 2e-6 and np.isfinite(q).all())
    boundary = bool(min(q) < 1e-6)
    return q, ok, boundary, resid
