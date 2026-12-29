from common import *
settings = json.loads((root / 'configs/microscopy.json').read_text(encoding='utf-8-sig'))


def dataset(assay):
    z = np.load(E / (assay + '_images.npz'))
    meta = json.loads((E / (assay + '_cells.json')).read_text())
    assert len(meta) == len(z['state']) == len(set((r['id'] for r in meta)))
    if assay == 'GAMMA':
        link = key(read(out, 'matched_cells'), 'object')
        assert len(link) == len(meta)
        for i, r in enumerate(meta):
            m = link[r['id']]
            assert m['image_role'] == r['role'] and m['well'] == r['well_id'] and (int(m['bright']) == z['state'][i]) and (float(m['intensity']) == r['readout'])
    return (meta, z['images'].astype('f'), z['nuclei'], z['cytoplasm'], z['cells'], z['state'].astype(int), z['readout'])


def summary(x):
    return dict(mean=x.mean(), sd=x.std(), minimum=x.min(), p05=np.quantile(x, 0.05), median=np.median(x), p95=np.quantile(x, 0.95), maximum=x.max())
if __name__ == '__main__':
    meta, x, n, c, f, y, t = dataset('GAMMA')
    distributions = []
    loss = []
    for role in ['train', 'validation', 'test', 'ood_test']:
        ix = np.array([i for i, r in enumerate(meta) if r['role'] == role])
        a = x[ix, 1]
        mask = f[ix]
        nuc = n[ix]
        wells = [meta[i]['well_id'] for i in ix]
        w = np.array([1 / wells.count(k) for k in wells])
        for name, v in [('nuclear_mean', t[ix]), ('nuclear_pixels', a[nuc]), ('foreground', a[mask]), ('exterior', a[~mask]), ('all', a.ravel())]:
            distributions.append(dict(role=role, region=name, cells=len(ix), wells=len(set(wells)), positive=y[ix].sum(), values=v.size, zero=(v == 0).mean(), above_01=(v > 0.1).mean(), clipped=(v >= 1).mean(), **summary(v)))
        for k in [0, 0.02, 0.04, 0.08, 0.1, 0.2]:
            e = np.abs(a - k)
            wt = 1 + 2 * mask
            avg = lambda q: np.average(q.mean((1, 2)), weights=w)
            loss.append(dict(role=role, constant=k, foreground_share=avg(mask), exterior_weight=avg(~mask) / avg(wt), nuclear_weight=avg(nuc * wt) / avg(wt), nucleus_outside=(nuc & ~mask).sum() / nuc.sum(), original=avg(e * wt), foreground=np.average((e * mask).sum((1, 2)) / mask.sum((1, 2)), weights=w), nuclear=np.average(abs(t[ix] - k), weights=w)))
    save('intensity_regions', distributions)
    save('constant_loss_profile', loss)
    print(loss[:6])
