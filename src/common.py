import os, sys, json, csv, pickle, hashlib
from pathlib import Path
from collections import defaultdict, Counter
for k in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ[k] = '1'
sys.dont_write_bytecode = True
import numpy as np
root = Path(__file__).resolve().parents[1]
cfg = json.loads((root / 'configs/analysis.json').read_text(encoding='utf-8-sig'))
external = (root / os.environ.get('MICROSCOPY_ROOT', cfg['external_root'])).resolve()
out = root / 'results'
def asset(pattern):
    found=list(external.glob(pattern))
    if len(found)!=1:
        raise FileNotFoundError(f"Expected one {pattern} under {external}, found {len(found)}. Set MICROSCOPY_ROOT to the asset collection.")
    return found[0]
M=asset(cfg['marker'])
E=asset(cfg['images'])


def save(name, rows):
    rows = list(rows)
    assert rows
    with (out / (name + '.csv')).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys((k for r in rows for k in r))))
        writer.writeheader()
        writer.writerows(rows)


def dump(name, x):
    (out / (name + '.json')).write_text(json.dumps(x, indent=2, allow_nan=False))


def read(d, f):
    return list(csv.DictReader(open(d / (f + '.csv'), encoding='utf-8-sig')))


def key(rows, k='well'):
    a = {r[k]: r for r in rows}
    assert len(a) == len(rows)
    return a


def metrics(y, p):
    y = np.array(y, int)
    p = np.array(p, float)
    assert np.isfinite(p).all()
    if y.min() == y.max():
        return [np.nan] * 2
    a = p[y == 1, None]
    b = p[y == 0]
    au = ((a > b) + 0.5 * (a == b)).mean()
    ap = np.mean([y[p >= v].mean() for v in a[:, 0]])
    return [au, ap]


def interval(x, g, n=1, original=False, macro=True):
    x = np.asarray(x)
    g = np.asarray(g)
    u, ix = np.unique(g, return_inverse=True)
    s = np.bincount(ix, weights=x)
    c = np.bincount(ix)
    if macro:
        s = s / c
        c = np.ones(len(u))
    est = s.sum() / c.sum()
    if len(u) < 2:
        return dict(estimate=est)
    b = cfg['original_draws' if original else 'draws']
    rng = np.random.default_rng(cfg['seed'])
    if original:
        i = rng.integers(len(u), size=(b, len(u)))
        boot = s[i].sum(1) / c[i].sum(1)
    else:
        global cache
        if cache is None or cache.shape[1] != len(u):
            cache = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=b).astype(float)
        boot = cache @ s / (cache @ c)
    q = 0.025 / n
    l, h, a, d = np.quantile(boot, [0.025, 0.975, q, 1 - q])
    return dict(estimate=est, low=l, high=h, adjusted_low=a, adjusted_high=d, family_size=n, draws=b)
cache = None


def load():
    from evaluation.missing_marker_data import tnbc_data
    return tnbc_data(external)


def flatten(wells):
    import h5py
    cells = []
    features = []
    names = None
    meta = key(json.loads((E / 'GAMMA_cells.json').read_text()), 'id')
    manifest = key([r for r in read(M, 'SPLIT_MANIFEST') if r['dataset'] == 'TNBC'])
    for w in wells:
        well = w['id']
        r = manifest[well]
        assert w['role'] == r['role'] and w['group'] == r['group'] and (len(w['target']) == int(r['cells'])) and (sum(w['target']) == int(r['positives']))
        with h5py.File(external / w['provenance']) as f:
            channels = ['primary__primary4', 'secondary__propagate', 'tertiary__expanded']
            labels = [[v[0].decode() for v in f['definition/feature/' + k + '/object_features'][()]] for k in channels]
            assert labels[0][236] == 'roisize'
            if names is None:
                names = labels
            assert names == labels
            pos, = f['sample/0/plate/' + w['plate'] + '/experiment/' + well.split(':')[1] + '/position'].values()
            ids = [pos['object/' + k][()]['obj_label_id'] for k in channels]
            assert len(set(ids[0])) == len(ids[0]) and all((np.array_equal(ids[0], x) for x in ids))
            assert np.array_equal(w['marker'], pos['feature/' + channels[2] + '/object_features'][()][:, labels[2].index('spotfeatures_count')])
        features.append(w['cells'])
        for i, label in enumerate(ids[0]):
            obj = well + ':object' + str(label)
            area = float(w['cells'][i, 236])
            count = float(w['marker'][i])
            assert area > 0 and np.isfinite(area) and (count >= 0) and count.is_integer()
            row = dict(cell=well + ':' + str(i), object=obj, well=well, line=w['context'], plate=w['plate'], treatment=w['treatment'], group=w['group'], role=w['role'], area=area, count=count, density=count / area, high=int(w['target'][i]))
            if obj in meta:
                m = meta[obj]
                center = w['center'][i]
                assert m['source_index'] == i and m['object_label'] == label and ((external / m['source'].replace(chr(92),'/')).resolve() == (external / w['provenance']).resolve())
                assert (m['x'], m['y']) == (center['x'], center['y']) and m['plate'] == w['plate'] and (m['well_id'] == well) and (m['treatment'] == w['treatment']) and (m['group'] == w['group'])
                assert ('test' if m['role'] == 'ood_test' else m['role']) == w['role']
                row.update(image_role=m['role'], intensity=m['readout'], bright=m['state'])
            cells.append(row)
    assert len(set((r['object'] for r in cells))) == len(cells) and sum(('bright' in r for r in cells)) == len(meta)
    return (cells, np.concatenate(features), [ch + '.' + n for ch, cols in zip(['DAPI', 'Cy5'], names) for n in cols])


