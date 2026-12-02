import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from .structures import lipid_codes, ref_entry, n_chains, get_protein, xyz

# expected heavy atoms of standard residues (oxt optional)
sc_atoms = {'ALA': 'CB', 'ARG': 'CB CG CD NE CZ NH1 NH2', 'ASN': 'CB CG OD1 ND2',
                   'ASP': 'CB CG OD1 OD2', 'CYS': 'CB SG', 'GLN': 'CB CG CD OE1 NE2',
                   'GLU': 'CB CG CD OE1 OE2', 'GLY': '', 'HIS': 'CB CG ND1 CD2 CE1 NE2',
                   'ILE': 'CB CG1 CG2 CD1', 'LEU': 'CB CG CD1 CD2',
                   'LYS': 'CB CG CD CE NZ', 'MET': 'CB CG SD CE',
                   'PHE': 'CB CG CD1 CD2 CE1 CE2 CZ', 'PRO': 'CB CG CD', 'SER': 'CB OG',
                   'THR': 'CB OG1 CG2', 'TRP': 'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
                   'TYR': 'CB CG CD1 CD2 CE1 CE2 CZ OH', 'VAL': 'CB CG1 CG2'}
expected_atoms = {}
for residue, atoms in sc_atoms.items():
    expected_atoms[residue] = set(('N CA C O ' + atoms).split())
aas = 'ACDEFGHIKLMNPQRSTVWY'

def same_pairs(alignment, ref_seq, query_seq):
    # query -> ref positions (1-based) of identical aligned aas
    mapping = {}
    ref_blocks, query_blocks = alignment.aligned
    for (a, b), (c, d) in zip(ref_blocks, query_blocks):
        for i, j in zip(range(a, b), range(c, d)):
            if ref_seq[i] == query_seq[j] and ref_seq[i] in aas:
                mapping[j + 1] = i + 1
    return mapping

def res_map(ref_seq, query_seq, observed):
    # map query label_seq_id onto ref label_seq_id w global alignment
    if ref_seq == query_seq:
        mapping = {}
        for i in range(1, len(ref_seq) + 1):
            mapping[i] = i
        return mapping

    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -3
    aligner.open_gap_score = -5  # gaps are costly, few long ones
    aligner.extend_gap_score = -.2
    alignments = aligner.align(ref_seq, query_seq)
    mapping = same_pairs(alignments[0], ref_seq, query_seq)

    # drop residues that map diff in equally good alignments
    ambiguous = set()
    for alignment in alignments:
        other = same_pairs(alignment, ref_seq, query_seq)
        for j in observed:
            if mapping.get(j) != other.get(j):
                ambiguous.add(j)
    for j in ambiguous:
        mapping.pop(j, None)
    return mapping

def res_contacts(p, lipids, cutoff=4.):
    # closest lipid heavy atom to each residue
    # and is the residue complete?
    a = p[['chain', 'seq', 'comp', 'auth_seq', 'atom']].copy()
    if len(lipids) > 0:
        a['distance'] = cKDTree(xyz(lipids)).query(xyz(p), k=1)[0]
    else:
        a['distance'] = np.inf

    g = a.groupby(['chain', 'seq', 'comp', 'auth_seq'], as_index=False)
    out = g.agg(distance=('distance', 'min'), atoms=('atom', set))
    complete = []
    for comp, atoms in zip(out.comp, out.atoms):
        complete.append(comp in expected_atoms and expected_atoms[comp].issubset(atoms))
    out['complete'] = complete
    out['contact'] = out.distance <= cutoff
    return out.drop(columns='atoms')

def contact_table(manifest, cifs):
    # per residue, per subunit lipid dists for each entry
    rows = []
    for pdb_id, system in zip(manifest.pdb, manifest.system):
        entry = cifs[pdb_id]
        reference = cifs[ref_entry[system]]
        p, seq = get_protein(entry['atoms'], entry['seqs'], n_chains[system])
        _, ref_seq = get_protein(reference['atoms'], reference['seqs'], n_chains[system])
        mapping = res_map(ref_seq, seq, set(p.seq))

        # keep mapped residues w the same aa as the ref
        p['reference_seq'] = p.seq.map(mapping)
        p = p[p.reference_seq.notna()].copy()
        p['reference_seq'] = p.reference_seq.astype(int)
        same = []
        for comp, i in zip(p.comp, p.reference_seq):
            same.append(seq1(comp, undef_code='X') == ref_seq[i - 1])
        p = p[same]

        # contacts w any lipid ('any') and w each lipid type
        t = entry['atoms']
        lipids = t[~t.entity.isin(entry['seqs']) & t.comp.isin(lipid_codes)]
        for category in ['any'] + sorted(set(lipids.comp)):
            if category == 'any':
                selected = lipids
            else:
                selected = lipids[lipids.comp == category]
            a = res_contacts(p, selected)
            a['query_seq'] = a.seq
            a['seq'] = a.seq.map(mapping).astype(int)
            a['system'] = system
            a['pdb'] = pdb_id
            a['category'] = category
            rows.append(a)
    return pd.concat(rows, ignore_index=True)

def barcode(contacts, manifest, system, cutoff):
    # frac of subunits w a modeled contact per entry (rows) and position (columns)
    # only complete residues count
    # a position needs to be complete in all subunits
    a = contacts[(contacts.system == system) & (contacts.category == 'any')].copy()
    # 1 = contact, 0 = no contact, nan = incomplete residue
    a['hit'] = (a.distance <= cutoff).astype(float).where(a.complete)
    fraction = a.groupby(['pdb', 'seq']).hit.mean().unstack()
    n_complete = a.groupby(['pdb', 'seq']).hit.count().unstack()
    b = fraction.where(n_complete == n_chains[system])

    # rows in the manifest order
    b = b.reindex(manifest[manifest.system == system].pdb)

    # trpv1 ref pocket: pi contacts in 8T0E and lpa contacts in 8T0C
    pocket = set()
    if system == 'trpv1':
        pi = (contacts.pdb == '8T0E') & (contacts.category == '8IJ')
        lpa = (contacts.pdb == '8T0C') & (contacts.category == 'NKN')
        r = contacts[pi | lpa]
        pocket = set(r.seq[r.distance <= cutoff])
    return b, pocket

def jaccard(x, y):
    # weighted jaccard disagreement between 2 barcode rows
    den = np.maximum(x, y).sum()
    if den == 0:
        return np.nan
    return 1 - np.minimum(x, y).sum() / den

def barcode_stats(contacts, manifest, cutoff):
    # barcodes, variability, and pairwise disagreement per system
    # only positions resolved in all entries
    pairs = []
    stats = []
    barcodes = {}
    series = dict(zip(manifest.pdb, manifest.series))
    for system in ['trpv1', 'glic']:
        b, pocket = barcode(contacts, manifest, system, cutoff)
        b = b.loc[:, b.notna().all(axis=0)]
        barcodes[system] = (b, pocket)

        groups = {'all': list(b.columns)}
        if system == 'trpv1':
            groups['reference pocket'] = [c for c in b.columns if c in pocket]
            groups['other positions'] = [c for c in b.columns if c not in pocket]

        for site_class, cols in groups.items():
            v = b[cols]
            vmin = v.min()
            vmax = v.max()
            ever = vmax > 0
            varied = ever & (vmax > vmin)
            absent = ever & (vmin == 0)
            # partial subunit occ != absent from a structure
            partial = ever & (vmin < 1)
            n_ever = ever.sum()
            stats.append(dict(system=system, site_class=site_class, cutoff=cutoff,
                              structures=len(b), positions=len(cols), ever=int(n_ever),
                              varied=int(varied.sum()), ever_absent=int(absent.sum()),
                              varied_fraction=varied.sum() / n_ever,
                              ever_absent_fraction=absent.sum() / n_ever,
                              partial_or_absent_fraction=partial.sum() / n_ever))

            ids = list(b.index)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    x = v.loc[ids[i]].to_numpy(float)
                    y = v.loc[ids[j]].to_numpy(float)
                    if series[ids[i]] == series[ids[j]]:
                        pair_type = 'within series'
                    else:
                        pair_type = 'between groups'
                    pairs.append(dict(system=system, site_class=site_class, pdb1=ids[i],
                                      pdb2=ids[j], cutoff=cutoff, pair_type=pair_type,
                                      distance=jaccard(x, y)))
    return pd.DataFrame(pairs), pd.DataFrame(stats), barcodes
