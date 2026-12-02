# noting that 8T0E is missing 23 pore-turret residues, so label = author - 23 after residue 603
import json
import os
import re
import numpy as np
import pandas as pd
import requests
from Bio.SeqUtils import seq1
from .structures import ref_entry

uniprot_ids = {'trpv1': 'O35433', 'glic': 'Q7NDN8'}
flanks = {'trpv1': ('pre-S1', 'TRP'), 'glic': ('ECD', 'C-term')}

def get_uniprot(accession, data_dir):
    # seq and tm segments of a uniprot entry
    path = f'{data_dir}/{accession}.json'
    if not os.path.exists(path):
        r = requests.get(f'https://rest.uniprot.org/uniprotkb/{accession}.json', timeout=30)
        r.raise_for_status()
        with open(path, 'w') as f:
            f.write(r.text)
    with open(path) as f:
        entry = json.load(f)

    segments = []
    n_unnamed = 0
    for feature in entry['features']:
        if feature['type'] not in ['Transmembrane', 'Intramembrane']:
            continue
        start = feature['location']['start']['value']
        end = feature['location']['end']['value']
        match = re.search(r'Name=(\w+)', feature.get('description', ''))
        if feature['type'] == 'Intramembrane':
            name = 'P'
        elif match:
            name = match.group(1)
        else:
            # unnamed helices (glic) become M1, M2, ...
            n_unnamed += 1
            name = f'M{n_unnamed}'
        segments.append((name, start, end))
    # in seq order
    segments = sorted(segments, key=lambda s: s[1])
    return entry['sequence']['value'], segments

def ref_numbering(contacts, system, data_dir):
    # label -> author offsets and tm segments for one system
    ref = contacts[(contacts.pdb == ref_entry[system]) & (contacts.category == 'any')]
    ref = ref.drop_duplicates('seq')
    auth = pd.to_numeric(ref.auth_seq, errors='coerce')
    ref = ref[auth.notna()]
    auth = auth[auth.notna()].astype(int).to_numpy()
    letters = np.array([seq1(c) for c in ref.comp])

    # shift between author and uniprot numbering w the best match
    seq, segments = get_uniprot(uniprot_ids[system], data_dir)
    seq = np.array(list(seq))
    shift, identity = 0, -1
    for trial in range(-200, 201):  # +-200 is plenty for these 2
        idx = auth + trial - 1
        inside = (idx >= 0) & (idx < len(seq))
        trial_ident = (seq[idx[inside]] == letters[inside]).sum() / len(idx)
        if trial_ident > identity:
            shift, identity = trial, trial_ident

    segs = []
    for name, start, end in segments:
        segs.append((name, start - shift, end - shift))
    labels = [f'{name} {start}-{end}' for name, start, end in segs]
    print(f'{system}: author = uniprot - {shift}, identity {identity:.3f},',
          ', '.join(labels))

    # unmodeled positions get the offset if both agree
    offset = pd.Series(auth - ref.seq.to_numpy(), index=ref.seq.to_numpy()).sort_index()
    full = offset.reindex(range(offset.index.min(), offset.index.max() + 1))
    filled = full.ffill().where(full.ffill() == full.bfill())
    return dict(offset=filled, segments=segs, flanks=flanks[system])

def auth_num(numbering, label):
    # author residue number of a ref label_seq_id
    val = numbering['offset'].get(label, np.nan)
    if np.isfinite(val):
        return int(label + val)
    return None

def region(numbering, author):
    # segment w the residue, or its linker ('S4-S5') or flank
    segments = numbering['segments']
    if author is None:
        return '?'
    for name, start, end in segments:
        if start <= author <= end:
            return name
    before = [name for name, start, end in segments if end < author]
    after = [name for name, start, end in segments if start > author]
    if not before:
        return numbering['flanks'][0]
    if not after:
        return numbering['flanks'][1]
    return f'{before[-1]}-{after[0]}'
