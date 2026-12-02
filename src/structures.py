import os
import re
import pandas as pd
import requests
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

# ystem, pdb id, condition, deposition series
# condition = row labels in fig 2, series = white lines + same vs diff pairs
entries = [
    ('trpv1', '8T0E', 'LPA 0', 'LPA series'),
    ('trpv1', '8T0Y', 'LPA 1', 'LPA series'),
    ('trpv1', '8T3L', 'LPA 2 adjacent', 'LPA series'),
    ('trpv1', '8T10', 'LPA 2 opposite', 'LPA series'),
    ('trpv1', '8T3M', 'LPA 3', 'LPA series'),
    ('trpv1', '8T0C', 'LPA 4', 'LPA series'),
    ('trpv1', '8U3J', 'Empty pocket 4 C', 'Empty pocket 4 C'),
    ('trpv1', '8U3L', 'Empty pocket 25 C', 'Empty pocket 25 C'),
    ('trpv1', '8U4D', 'PI-Br4 consensus', 'PI-Br4'),
    ('trpv1', '8U43', 'PIP2-Br4', 'PIP2-Br4'),
    ('trpv1', '8U30', 'diC8-PIP2 closed', 'diC8-PIP2'),
    ('trpv1', '8U2Z', 'diC8-PIP2 dilated', 'diC8-PIP2'),
    ('glic', '8I42', 'pH 7.5', 'pH 7.5'),
    ('glic', '8I47', 'pH 5.5', 'pH 5.5'),
    ('glic', '8I48', 'pH 4 C1', 'pH 4'),
    ('glic', '8WCQ', 'pH 4 C2', 'pH 4'),
    ('glic', '8WCR', 'pH 4 open', 'pH 4'),
    ('glic', '8JJ3', 'pH 2.5 open', 'pH 2.5'),
    ('glic', '8I41', 'pH 7.5 asolectin', 'pH 7.5 asolectin'),
]
manifest = pd.DataFrame(entries, columns=['system', 'pdb', 'condition', 'series'])

# modeled lipids (ccd id: lipid type)
lipid_codes = {'8IJ': 'PI', 'NKN': 'LPA', 'VPN': 'PI-Br4', 'V5H': 'PIP2-Br4',
               'PIO': 'diC8-PIP2', 'PEE': 'PE-like', 'PLC': 'PC-like', '3PH': 'PA-like',
               '85R': 'PI', 'PCW': 'PC-like', 'CLR': 'cholesterol'}

# ref entry and n subunits per system
ref_entry = {'trpv1': '8T0E', 'glic': '8I42'}
n_chains = {'trpv1': 4, 'glic': 5}

# mmcif atom_site columns we keep
cif_cols = {'chain': 'label_asym_id', 'auth_chain': 'auth_asym_id',
                'entity': 'label_entity_id', 'seq': 'label_seq_id',
                'auth_seq': 'auth_seq_id', 'comp': 'label_comp_id',
                'atom': 'label_atom_id', 'element': 'type_symbol', 'alt': 'label_alt_id',
                'model': 'pdbx_PDB_model_num', 'occupancy': 'occupancy',
                'x': 'Cartn_x', 'y': 'Cartn_y', 'z': 'Cartn_z'}

def get_cif(pdb_id, data_dir):
    path = f'{data_dir}/{pdb_id}.cif'
    if not os.path.exists(path):
        r = requests.get(f'https://files.rcsb.org/download/{pdb_id}.cif', timeout=45)  # big files
        r.raise_for_status()
        with open(path, 'wb') as f:
            f.write(r.content)
    return path

def read_cif(path):
    # heavy atoms of model 1, polymer seqs, raw cif dict
    d = MMCIF2Dict(path)
    n = len(d['_atom_site.Cartn_x'])
    table = {}
    for name, key in cif_cols.items():
        table[name] = d.get('_atom_site.' + key, ['?'] * n)
    tab = pd.DataFrame(table)
    tab[['x', 'y', 'z']] = tab[['x', 'y', 'z']].astype(float)

    hydrogen = tab.element.str.upper().isin(['H', 'D'])
    tab = tab[(tab.model == '1') & ~hydrogen].copy()
    tab = tab[pd.to_numeric(tab.occupancy, errors='coerce').fillna(1) > 0]

    # keep the highest occupancy alt of each atom
    tab['occ_num'] = pd.to_numeric(tab.occupancy, errors='coerce').fillna(1)
    tab = tab.sort_values('occ_num', ascending=False)
    tab = tab.drop_duplicates(['chain', 'seq', 'auth_seq', 'comp', 'atom'])

    ids = d.get('_entity_poly.entity_id', [])
    codes = d.get('_entity_poly.pdbx_seq_one_letter_code_can', [])
    seqs = {}
    for entity, code in zip(ids, codes):
        seqs[entity] = re.sub(r'\s+', '', code)
    return dict(atoms=tab, seqs=seqs, cif=d)

def load_cifs(manifest, data_dir):
    # download (1st time only) and read each entry
    cifs = {}
    for pdb_id in manifest.pdb:
        cifs[pdb_id] = read_cif(get_cif(pdb_id, data_dir))
    return cifs

def get_protein(tab, seqs, nchains):
    # longest polymer entity in exactly nchains chains
    best_p, best_seq = None, ''
    for entity, seq in seqs.items():
        p = tab[(tab.entity == entity) & tab.seq.str.fullmatch(r'\d+')].copy()
        if p.chain.nunique() == nchains and len(seq) > len(best_seq):
            best_p, best_seq = p, seq
    best_p['seq'] = best_p.seq.astype(int)
    return best_p, best_seq

def xyz(t):
    return t[['x', 'y', 'z']].to_numpy(float)
