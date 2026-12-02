# synth benchmarks
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import ndtri
from .occupancy import truth_probs, show_metrics, true_metrics, covar_check, hard_counts
from .inference import (modes, noise_cov, draw_states, draw_scores, cal_states, calibrate, score_ll, fit_pops)

score_methods = ['counting', 'diagonal', 'calibrated', 'oracle']

def fill_a_row(q, truth, method, mode, rep, model, acc, shift, n_cal,
               ok=True, boundary=False, opt=np.nan, moment_kappa=np.nan):
    vals = show_metrics(q)
    actual = true_metrics(truth)
    row = dict(truth=truth, method=method, mode=mode, rep=rep, model=model,
               nominal_accuracy=acc, shift=shift, n_cal=n_cal,
               success=ok, boundary=boundary, optimality_residual=opt,
               moment_kappa=moment_kappa,
               delta=vals[0], C=vals[1], contrast=vals[2],
               true_delta=actual[0], true_C=actual[1], true_contrast=actual[2])
    for i, v in enumerate(q):
        row[f'p{i}'] = v
    return row

def score_exp(truths, modes, n_test, n_cal, reps, seed, acc=.65, shift=0,
              methods=score_methods, seed_offset=0):
    # simulate site scores and estimate class pops per method
    seed = seed + int(1000 * acc) + int(1000 * shift) + n_cal + seed_offset
    rng = np.random.default_rng(seed)
    mu = ndtri(acc)
    rows = []

    for truth in truths:
        for mode in modes:
            cov = noise_cov(mode, .5)  # shared noise sd .5
            cal_cov = noise_cov(mode, .5 * (1 + shift))

            for rep in range(reps):
                # calibrate on endpoint controls then sim test particles
                cal = cal_states(rng, n_cal)
                b, m, V = calibrate(draw_scores(rng, cal, mu, cal_cov), cal)
                states = draw_states(rng, truth_probs[truth], n_test)
                y = draw_scores(rng, states, mu, cov)

                if 'counting' in methods:
                    q = hard_counts(y > b)
                    rows.append(fill_a_row(q, truth, 'counting', mode, rep, 'count', acc, shift, n_cal))

                likelihoods = [('diagonal', (b, m, np.diag(np.diag(V)))),
                               ('calibrated', (b, m, V)),
                               ('oracle', (np.zeros(4), mu, cov))]
                for method, pars in likelihoods:
                    if method not in methods:
                        continue
                    q, ok, boundary, resid = fit_pops(score_ll(y, *pars))

                    # covar-subtraction kappa too, for comparison
                    moment = np.nan
                    if method == 'calibrated':
                        mol_cov = np.cov(y.T, ddof=1) - V
                        moment = covar_check(mol_cov) / (4 * m * m)
                    elif method == 'oracle':
                        mol_cov = np.cov(y.T, ddof=1) - cov
                        moment = covar_check(mol_cov) / (4 * mu * mu)

                    rows.append(fill_a_row(q, truth, method, mode, rep, 'free', acc, shift, n_cal, ok, boundary, resid, moment))
    return pd.DataFrame(rows)


def sens_exp(n_test, n_cal, reps, seed):
    # higher accuracy and calib mismatch
    # (30% larger shared-noise sd)
    truths = ['independent', 'adj']
    parts = [score_exp(truths, modes, n_test, n_cal, reps, seed, .84,
                       seed_offset=10000),
             score_exp(truths, modes, n_test, n_cal, reps, seed, .65, shift=.30,
                       seed_offset=20000),
             score_exp(truths, modes, n_test, n_cal, reps, seed, .84, shift=.30,
                       seed_offset=25000)]
    return pd.concat(parts, ignore_index=True)


def ncal_sweep(n_test, sizes, reps, seed):
    # calibrated and oracle fits for several calib set sizes
    parts = []
    for n in sizes:
        parts.append(score_exp(['adj'], ['independent', 'first harmonic'],
                               n_test, n, reps, seed,
                               methods=('calibrated', 'oracle'), seed_offset=40000))
    return pd.concat(parts, ignore_index=True)


def var_fit(ncal_res, mode, n_test):
    # fit var_cal = var_oracle + beta * n_test / n_cal, one error mode
    fits = ncal_res[ncal_res.success & (ncal_res['mode'] == mode)]
    oracle = fits[fits.method == 'oracle']
    oracle_sd = np.std(oracle.contrast - oracle.true_contrast, ddof=1)

    sizes = sorted(set(fits.n_cal))
    cal_vars = []
    for n in sizes:
        cal_fits = fits[(fits.method == 'calibrated') & (fits.n_cal == n)]
        cal_vars.append(np.var(cal_fits.contrast - cal_fits.true_contrast, ddof=1))

    # least squares w beta >= 0
    x = n_test / np.array(sizes, float)
    beta = nnls(x[:, None], np.array(cal_vars) - oracle_sd**2)[0][0]
    return oracle_sd, beta


def replay_moments(truths, n_test, n_cal, reps, seed):
    # redo the score draws (same rng order)
    # no refitting
    # covar-subtraction kappa and C on the same particles as score_exp
    acc = .65
    rng = np.random.default_rng(seed + int(1000 * acc) + n_cal)
    mu = ndtri(acc)
    rows = []

    for truth in truths:
        for mode in modes:
            cov = noise_cov(mode, .5)
            for rep in range(reps):
                cal = cal_states(rng, n_cal)
                b, m, V = calibrate(draw_scores(rng, cal, mu, cov), cal)
                states = draw_states(rng, truth_probs[truth], n_test)
                y = draw_scores(rng, states, mu, cov)
                score_cov = np.cov(y.T, ddof=1)

                for method, amp, noise in [('calibrated', m, V), ('oracle', mu, cov)]:
                    mol_cov = (score_cov - noise) / (4 * amp**2)
                    rows.append(dict(truth=truth, mode=mode, rep=rep, method=method,
                                     replay_kappa=covar_check(mol_cov),
                                     moment_C=mol_cov[np.triu_indices(4, 1)].mean()))
    return pd.DataFrame(rows)
