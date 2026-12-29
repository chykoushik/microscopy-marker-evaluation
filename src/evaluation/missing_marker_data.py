from pathlib import Path
import csv
import hashlib
import json

import h5py
import numpy as np


def rng(key):
    return np.random.default_rng(int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16))


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def tnbc(root):
    from common import asset,cfg
    plan = read(asset(cfg['ledger']))
    source = asset(cfg['cells'])
    roles = {}
    for context in ['MDA231', 'MDA468']:
        controls = sorted([r for r in plan if r['cell_line'] == context and r['role'] == 'control'], key=lambda r: rng('localize|' + context + r['well']).random())
        for i, row in enumerate(controls):
            roles[context + ':' + row['well']] = 'reference' if i < 10 else 'train' if i < 16 else 'validation' if i < 21 else 'calibration' if i < 25 else 'test'
    wells = []
    marker_index = None
    for candidate in source.rglob('*.ch5'):
        with h5py.File(candidate, 'r') as stream:
            key = 'definition/feature/tertiary__expanded/object_features'
            if key in stream:
                names = [v[0].decode() for v in stream[key][()]]
                marker_index = names.index('spotfeatures_count')
                break
    if marker_index is None:
        raise ValueError('Missing marker definition')
    for row in plan:
        context = row['cell_line']
        path = source / context / Path(row['destination'].replace(chr(92),'/')).name
        with h5py.File(path, 'r') as stream:
            position = next(iter(stream['sample/0/plate/' + row['plate'] + '/experiment/' + row['well'] + '/position'].values()))
            feature = position['feature']
            if 'primary__primary4/object_features' not in feature:
                continue
            arrays = [feature[key]['object_features'][()] for key in ['primary__primary4', 'secondary__propagate', 'tertiary__expanded']]
            if not len(arrays[0]):
                continue
            if len({len(v) for v in arrays}) != 1:
                raise ValueError('Channel join mismatch')
            centers = [feature[key]['center'][()] for key in ['primary__primary4', 'secondary__propagate', 'tertiary__expanded']]

            if not np.array_equal(centers[0], centers[2]):
                raise ValueError('Marker center mismatch')
            cells = np.concatenate(arrays[:2], axis=1).astype(np.float32)
            marker = arrays[2][:, marker_index].astype(float)
        key = context + ':' + row['well']
        label = int(row['treatment'] != 'DMSO')
        if len(cells) == 0:
            continue
        wells.append(dict(id=key, cells=cells, marker=marker, context=context, label=label,
                          role=row['role'] if label else roles[key], treatment=row['treatment'],
                          group=row['treatment'] if label else key, plate=row['plate'],
                          provenance=str(path.relative_to(root)), center=centers[0]))
    return wells



from sklearn.decomposition import PCA
def tnbc_data(root):
    wells=tnbc(root)
    cutoffs={'MDA231':19.,'MDA468':21.}
    for w in wells:
        w['target']=(w['marker']>cutoffs[w['context']]).astype(np.int64)
        w['counts']=w['marker'].astype(np.float32)
        w['cutoff']=cutoffs[w['context']]
        w['channels']=['DAPI','Cy5_tubulin']
        w['dataset']='TNBC'
    return wells


class Channels:
    def fit(self,wells):
        train=[w for w in wells if w['role']=='train']
        self.fit_ids=[w['id'] for w in train]
        values=np.concatenate([w['cells'] for w in train])
        self.groups=len(train[0]['channels'])
        raw=np.nan_to_num(values,nan=0.,posinf=0.,neginf=0.)
        self.center=np.median(raw,axis=0)
        self.scale=np.maximum(np.quantile(raw,.75,axis=0)-np.quantile(raw,.25,axis=0),1e-3)
        raw=np.clip((raw-self.center)/self.scale,-12,12)
        self.pcas=[]
        for group in np.array_split(np.arange(raw.shape[1]),self.groups):
            self.pcas.append((group,PCA(n_components=min(24,len(group)),random_state=719).fit(raw[:,group])))
        return self

    def transform(self,x):
        raw=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
        raw=np.clip((raw-self.center)/self.scale,-12,12)
        values=[]
        for group,pca in self.pcas:
            z=pca.transform(raw[:,group]);z=z/np.sqrt(np.maximum(pca.explained_variance_,.1))
            if z.shape[1]<24:z=np.pad(z,((0,0),(0,24-z.shape[1])))
            values.append(np.clip(z,-8,8))
        return np.stack(values,axis=1).astype(np.float32)


def arrays(wells,frame,roles=('train',)):
    own=[w for w in wells if w['role'] in roles]
    return dict(x=np.concatenate([frame.transform(w['cells']) for w in own]),y=np.concatenate([w['target'] for w in own]),
                weights=np.concatenate([np.full(len(w['cells']),1/len(w['cells'])) for w in own]),
                well=np.concatenate([np.full(len(w['cells']),i) for i,w in enumerate(own)]),
                context=np.concatenate([np.full(len(w['cells']),sorted({v['context'] for v in own}).index(w['context'])) for w in own]),
                counts=np.concatenate([w.get('counts',np.zeros(len(w['cells']))) for w in own]),wells=own)


