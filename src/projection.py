import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import ndtri
from .occupancy import all_states, n_bound, n_adj, truth_probs, hard_counts
from .inference import draw_states, fit_pops
from .experiments import fill_a_row
from .structures import get_protein, xyz

# atomic numbers as a rough scattering weight
atomic_num = {'C': 6, 'N': 7, 'O': 8, 'P': 15, 'S': 16, 'BR': 35}
# covalent radii (A) for the bond fallback
cov_radii = {'C': .76, 'N': .71, 'O': .66, 'P': 1.07, 'S': 1.05, 'BR': 1.20}

def lig_copies(t, comp):
    # atoms of each copy of a ligand
    copies = []
    for key, atoms in t[t.comp == comp].groupby(['chain', 'auth_seq', 'comp']):
        copies.append(atoms)
    return copies

def kabsch(moving, fixed):
    # rotation R and shift so moving @ R + shift matches fixed
    a = moving - moving.mean(axis=0)
    b = fixed - fixed.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.eye(3)
    d[-1, -1] = np.linalg.det(u @ vt)
    R = u @ d @ vt
    shift = fixed.mean(axis=0) - moving.mean(axis=0) @ R
    return R, shift

def align_ends(cifs):
    # align 8T0C onto 8T0E w the tm c-alpha atoms
    p0, _ = get_protein(cifs['8T0E']['atoms'], cifs['8T0E']['seqs'], 4)
    p1, _ = get_protein(cifs['8T0C']['atoms'], cifs['8T0C']['seqs'], 4)

    ca0 = p0[p0.atom == 'CA'].drop_duplicates(['auth_chain', 'seq'])
    ca1 = p1[p1.atom == 'CA'].drop_duplicates(['auth_chain', 'seq'])
    paired = ca0.merge(ca1, on=['auth_chain', 'seq', 'comp'], suffixes=('_0', '_1'))
    tm = pd.to_numeric(paired.auth_seq_0, errors='coerce').between(430, 680)  # trpv1 tm region
    if tm.sum() >= 80:
        paired = paired[tm]

    fixed = paired[['x_0', 'y_0', 'z_0']].to_numpy()
    moving = paired[['x_1', 'y_1', 'z_1']].to_numpy()
    R, shift = kabsch(moving, fixed)
    rms = np.sqrt(np.mean(np.sum((moving @ R + shift - fixed)**2, axis=1)))
    print('endpoint ca rmsd:', round(rms, 2), 'A, matched atoms:', len(paired))

    # pore frame: pore axis = normal to the plane of the 4 chain centers
    centers = []
    for chain, atoms in p0[p0.atom == 'CA'].groupby('chain'):
        centers.append(xyz(atoms).mean(axis=0))
    centers = np.array(centers)
    center = centers.mean(axis=0)
    _, _, vt = np.linalg.svd(centers - center)
    axis = vt[-1]
    e1 = vt[0]
    e2 = np.cross(axis, e1)
    basis = np.column_stack([e1, e2, axis])
    return p0, R, shift, center, basis

def p_xyz(a):
    return xyz(a[a.element.str.upper() == 'P'])[0]

def atom_wts(a):
    return np.array([atomic_num[e.upper()] for e in a.element], float)

def flip_up(p0, center, basis):
    # flip for display so +z is extracellular
    # (ankyrin repeats, residues < 360, go down)
    residues = pd.to_numeric(p0.auth_seq, errors='coerce')
    ard = p0[(p0.atom == 'CA') & residues.lt(360)]
    z = ((xyz(ard) - center) @ basis)[:, 2].mean()
    if z > 0:
        return np.array([1., -1., -1.])
    return np.ones(3)

def lig_bonds(atoms, coords, cif):
    # heavy atom bonds from the cif bond dict or covalent distances
    atom_index = {name: i for i, name in enumerate(atoms.atom)}
    comp = atoms.comp.iloc[0]
    bonds = set()
    pairs = zip(cif.get('_chem_comp_bond.comp_id', []),
                cif.get('_chem_comp_bond.atom_id_1', []),
                cif.get('_chem_comp_bond.atom_id_2', []))
    for cid, a, b in pairs:
        if cid == comp and a in atom_index and b in atom_index:
            bonds.add(tuple(sorted((atom_index[a], atom_index[b]))))
    if bonds:
        return np.asarray(sorted(bonds), dtype=int).reshape(-1, 2)

    # fallback: covalent distance cutoffs per element
    r = np.array([cov_radii[e.upper()] for e in atoms.element])
    d = cdist(coords, coords)
    mask = np.triu((d > .5) & (d <= r[:, None] + r[None, :] + .35), k=1)
    return np.argwhere(mask)

def mol_scene(p0, center, basis, vis, pis, lpas, pi, lpa, matches, order, cifs):
    # c-alpha traces (residues 420-720) and aligned lipids
    residues = pd.to_numeric(p0.auth_seq, errors='coerce')
    ca = p0[(p0.atom == 'CA') & residues.between(420, 720)]

    traces = []
    for chain, group in ca.groupby('chain', sort=True):
        group = group.sort_values('seq')
        points = ((xyz(group) - center) @ basis) * vis
        # don't draw across missing residues or big ca jumps
        gaps = np.diff(group.seq.to_numpy()) != 1
        jumps = np.linalg.norm(np.diff(points, axis=0), axis=1) > 5.0  # ca-ca is ~3.8 A
        split = np.flatnonzero(gaps | jumps) + 1
        for part in np.split(points, split):
            if len(part) >= 2:
                traces.append(part)

    lipids = []
    for j, i in enumerate(order):
        endpoints = [('pi', pi[i], pis[j], cifs['8T0E']['cif']),
                     ('lpa', lpa[matches[i]], lpas[j], cifs['8T0C']['cif'])]
        for kind, atoms, coords, cif in endpoints:
            bonds = lig_bonds(atoms, coords, cif)
            lipids.append(dict(kind=kind, coords=coords, bonds=bonds))
    return dict(traces=traces, lipids=lipids)

def make_templates(cifs):
    # signed lpa - pi templates for the 4 sites + the molecule view
    p0, R, shift, center, basis = align_ends(cifs)
    pi = lig_copies(cifs['8T0E']['atoms'], '8IJ')
    lpa = lig_copies(cifs['8T0C']['atoms'], 'NKN')

    # match each lpa to a pi site by aligned phosphorus positions
    p = np.array([p_xyz(a) for a in pi])
    l = np.array([p_xyz(a) @ R + shift for a in lpa])
    i, j = linear_sum_assignment(cdist(p, l))
    matches = dict(zip(i, j))
    dists = np.linalg.norm(p[i] - l[j], axis=1)
    print('matched phosphorus distances (A):', dists.round(2))

    # sort the sites around the pore
    vis = flip_up(p0, center, basis)
    local = (p - center) @ basis
    order = np.argsort(np.arctan2(local[:, 1], local[:, 0]))

    templates = []
    prox = []
    pis = []
    lpas = []
    for i in order:
        a = pi[i]
        b = lpa[matches[i]]
        x = (xyz(a) - center) @ basis
        y = (xyz(b) @ R + shift - center) @ basis
        weights = np.concatenate([-atom_wts(a), atom_wts(b)])
        templates.append((np.vstack([x, y]), weights))
        pis.append(x * vis)
        lpas.append(y * vis)

        # sensitivity check: only atoms within 6 A of the phosphorus
        pp = (p_xyz(a) - center) @ basis
        lp = (p_xyz(b) @ R + shift - center) @ basis
        ia = np.linalg.norm(x - pp, axis=1) <= 6.
        ib = np.linalg.norm(y - lp, axis=1) <= 6.
        weights = np.concatenate([-atom_wts(a)[ia], atom_wts(b)[ib]])
        prox.append((np.vstack([x[ia], y[ib]]), weights))

    scene = mol_scene(p0, center, basis, vis, pis, lpas, pi, lpa, matches, order, cifs)
    return templates, prox, scene

def view_axes(v):
    # 2 image axes perpendicular to the view direction v
    v = v / np.linalg.norm(v)
    if abs(v[2]) < .95:
        ref = np.array([0., 0., 1.])
    else:
        ref = np.array([1., 0., 0.])
    x = np.cross(v, ref)
    x /= np.linalg.norm(x)
    y = np.cross(v, x)
    return np.column_stack([x, y])

def gram(templates, v, width=1.5):
    # overlap of projected gauss atoms between site templates
    B = view_axes(v)
    proj = [(x @ B, w) for x, w in templates]
    G = np.zeros((4, 4))
    for i in range(4):
        for j in range(i, 4):
            x, w = proj[i]
            y, z = proj[j]
            d2 = cdist(x, y, 'sqeuclidean')
            kernel = np.exp(-d2 / (4 * width**2)) / (4 * np.pi * width**2)
            G[i, j] = w @ kernel @ z
            G[j, i] = G[i, j]
    return G

def fib_views(n):
    # ~uniform view directions on the sphere
    i = np.arange(n)
    z = 1 - 2 * (i + .5) / n
    phi = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])

def proj_grams(templates, views, width=1.5):
    return np.array([gram(templates, v, width=width) for v in views])

def scale_dprime(grams, acc=.65):
    # common scale so the median single-site d' matches the accuracy
    dprime = 2 * ndtri(acc)
    scale = dprime**2 / np.median(np.diagonal(grams, axis1=1, axis2=2))
    return grams * scale, scale

def view_overlap(grams):
    # max normalized off-diag overlap per view
    diag = np.diagonal(grams, axis1=1, axis2=2)
    norm = grams / np.sqrt(diag[:, :, None] * diag[:, None, :])
    return np.max(np.abs(norm - np.eye(4)), axis=(1, 2))

def geom_diag(grams, label):
    # max overlap and min d' between adj and opp 2-ligand states, per view
    adj = all_states[(n_bound == 2) & (n_adj == 1)]
    opp = all_states[(n_bound == 2) & (n_adj == 0)]
    diffs = (adj[:, None, :] - opp[None, :, :]).reshape(-1, 4)
    quad = np.einsum('pi,nij,pj->np', diffs, grams, diffs)
    dprime = np.sqrt(np.maximum(0, quad))
    return pd.DataFrame(dict(model=label, max_overlap=view_overlap(grams),
                             min_pair_dprime=dprime.min(axis=1)))

def geom_check(grams, templates, prox, views):
    # overlap and d' for the main templates and other widths / atom sets
    rows = [geom_diag(grams, 'all atoms, 1.5 A width')]
    variants = [(templates, 1., 'all atoms, 1 A width'),
                (templates, 2., 'all atoms, 2 A width'),
                (prox, 1.5, 'p-proximal atoms, 1.5 A width')]
    for atom_set, width, label in variants:
        raw = proj_grams(atom_set, views, width=width)
        scaled, _ = scale_dprime(raw)
        rows.append(geom_diag(scaled, label))
    return pd.concat(rows, ignore_index=True)

def view_wts(views, mode):
    # isotropic or favoring side views
    if mode == 'isotropic':
        w = np.ones(len(views))
    else:
        w = np.exp(-.5 * (views[:, 2] / .18)**2)  # .18 -> clearly side-rich
    return w / w.sum()

def proj_ll(t, G, diagonal=False):
    # log p(t | s) = t.s - s.G.s / 2
    # diagonal=True ignores the cross-site overlap
    if diagonal:
        quad = np.diagonal(G, axis1=1, axis2=2) @ all_states.T
    else:
        quad = np.einsum('si,nij,sj->ns', all_states, G, all_states, optimize=True)
    return t @ all_states.T - .5 * quad

def proj_exp(grams, views, n_test, reps, seed):
    # counting, per-site and full-geometry fits on simmed projections
    rng = np.random.default_rng(seed + 45)
    rows = []
    ev, U = np.linalg.eigh(grams)
    roots = U * np.sqrt(np.maximum(ev, 0))[:, None, :]

    for truth in ('independent', 'adj'):
        for mode in ('isotropic', 'side-biased'):
            w = view_wts(views, mode)
            for rep in range(reps):
                s = draw_states(rng, truth_probs[truth], n_test)
                ids = rng.choice(len(views), n_test, p=w)
                G = grams[ids]
                # t | s ~ N(G s, G)
                noise = np.einsum('nij,nj->ni', roots[ids], rng.normal(size=s.shape))
                t = np.einsum('nij,nj->ni', G, s) + noise

                q = hard_counts(t > .5 * np.diagonal(G, axis1=1, axis2=2))
                rows.append(fill_a_row(q, truth, 'counting', mode, rep, 'count', .65, 0, 0))

                likelihoods = [('diagonal', True), ('full known geometry', False)]
                for method, diagonal in likelihoods:
                    ll = proj_ll(t, G, diagonal)
                    q, ok, boundary, resid = fit_pops(ll)
                    rows.append(fill_a_row(q, truth, method, mode, rep, 'free', .65, 0, 0,
                                           ok, boundary, resid))
    return pd.DataFrame(rows)
