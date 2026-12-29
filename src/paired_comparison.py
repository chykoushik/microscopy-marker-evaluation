from common import *
cells, _, _ = flatten(load())
area = pickle.loads((M / 'area_diagnostic.pkl').read_bytes())
for k, role in [('fit_ids', 'train'), ('calibration_ids', 'calibration')]:
    assert set(area[k]) == {r['well'] for r in cells if r['role'] == role}
test = defaultdict(list)
for r in cells:
    if r['role'] == 'test':
        test[r['well']].append(r)
w = key([r for r in read(M, 'SPLIT_MANIFEST') if r['role'] == 'test' and r['dataset'] == 'TNBC'])
a = key(read(M, 'AREA_ONLY_DIAGNOSTIC'))
assert a.keys() == w.keys()
t = read(M, 'TEST_WELL_RESULTS')
vals = {}
truth = {}
err = []
for name, mask in [('area', '11'), ('random_forest', '11'), ('gradient_boosting', '11'), ('count_tail', '11'), ('random_forest', '10'), ('gradient_boosting', '10')]:
    d = a if name == 'area' else key([r for r in t if r['dataset'] == 'TNBC' and r['method'] == name and (r['mask'] == mask) and (r['role'] == 'test')])
    assert d.keys() == w.keys()
    for k, r in d.items():
        assert all((r[j] == w[k][j] for j in ['cells', 'positives', 'context', 'group', 'dataset']))
        v = [float(r[j] or 'nan') for j in ['AUROC', 'AP']]
        assert np.isfinite(v).all() == (0 < int(r['positives']) < int(r['cells']))
        if name == 'area':
            x = np.log1p(np.array([r['area'] for r in test[k]], np.float32)[:, None])
            p = area['calibrator'].predict_proba(area['model'].decision_function(x)[:, None])[:, 1]
            for r, z in zip(test[k], p):
                r['area_score'] = z
            if np.isfinite(v).all():
                err.append(np.max(np.abs(np.array(metrics([r['high'] for r in test[k]], p)) - v)))
            continue
        tok = hashlib.sha256((k + mask).encode()).hexdigest()[:16]
        with np.load(M / 'predictions' / ('TNBC_' + name + '_' + tok + '.npz')) as z:
            y = z['truth']
            p = z['p']
            ids = z['cell_ids']
            assert list(ids) == [k + ':' + str(i) for i in range(int(r['cells']))] and len(p) == len(y) == len(ids) and (y.sum() == int(r['positives'])) and np.array_equal(truth.setdefault(k, y), y)
            assert [r['cell'] for r in test[k]] == list(ids) and np.array_equal(y, [r['high'] for r in test[k]])
            for r, zp in zip(test[k], p):
                r[name + mask] = zp
            if np.isfinite(v).all():
                err.append(np.max(np.abs(np.array(metrics(y, p)) - v)))
    vals[name + mask] = d
save('nuclear_area_predictions', [r for rows in test.values() for r in rows])
print('Maximum error', max(err))
dump('prediction_alignment', dict(maximum_metric_error=float(max(err)), wells=len(test), cells=sum(map(len, test.values())), archives=len(test) * 5))
ks = sorted((k for k in w if a[k]['AP']))
gs = np.array([w[k]['group'] for k in ks])
scores = ['area_score', 'random_forest11', 'gradient_boosting11', 'count_tail11', 'random_forest10', 'gradient_boosting10']
mat = np.array([[metrics([r['high'] for r in test[k]], [r[s] for r in test[k]]) for k in ks] for s in scores])
pairs = []
absolute = []
for j, metric in enumerate(['AUROC', 'AP']):
    u = sorted(set(gs))
    v = np.array([mat[:, gs == h, j].mean(1) for h in u]).T
    base = dict(metric=metric, wells=len(ks), groups=len(u), cells=sum((len(test[k]) for k in ks)), positive=sum((int(w[k]['positives']) for k in ks)))
    for i, s in enumerate(scores):
        absolute.append(dict(**base, method=s, **interval(v[i], u, original=True)))
    for i, b in [(1, 0), (2, 0), (2, 1), (3, 0), (1, 4), (2, 5)]:
        for original in [True, False]:
            pairs.append(dict(**base, method=scores[i], reference=scores[b], **interval(v[i] - v[b], u, 12, original)))
save('marker_comparisons', pairs)
save('marker_estimates', absolute)
pairs = []
diagnostics = []
individual = []
distribution = []
absolute = []
rows = read(E, 'RECONSTRUCTION_CELLS')
summ = read(E, 'BASELINE_RESULTS')
methods = ['unet', 'copy_structural', 'nearest_structural', 'zero', 'unet_dapi', 'unet_structural']
for assay in ['NF', 'GAMMA']:
    meta = json.load(open(E / (assay + '_cells.json')))
    z = np.load(E / (assay + '_RECONSTRUCTIONS.npz'))
    ix = z['indices']
    assert list(ix) == [i for i, r in enumerate(meta) if r['role'] != 'train']
    assert len(set((r['id'] for r in meta))) == len(meta)
    loc = {meta[i]['id']: j for j, i in enumerate(ix)}
    for role in ['test', 'ood_test']:
        a = key([r for r in meta if r['role'] == role], 'id')
        d = [key([r for r in rows if r['assay'] == assay and r['role'] == role and (r['method'] == m)], 'id') for m in methods]
        for t in d:
            assert t.keys() == a.keys()
            for k, r in t.items():
                assert all((r[j] == a[k][j] for j in ['well_id', 'group', 'role', 'context'])) and all((r[j] == d[0][k][j] for j in ['true_state', 'readout_true']))
                assert int(r['true_state']) == int(a[k]['state'])
        wells = defaultdict(list)
        for k in a:
            wells[a[k]['well_id']].append(k)
        ks = sorted(wells)
        gs = np.array([a[wells[k][0]]['group'] for k in ks])
        assert all((len(set((a[i]['group'] for i in v))) == 1 for v in wells.values()))
        y = np.array([int(d[0][k]['true_state']) for k in a])
        X = []
        for t, m in zip(d, methods):
            V = []
            for w in ks:
                v = [t[i] for i in wells[w]]
                V.append([*[np.mean([float(r[j]) for r in v]) for j in ['foreground_mae', 'ssim']], *metrics([r['true_state'] for r in v], [r['readout_pred'] for r in v])])
            b = next((r for r in summ if r['assay'] == assay and r['role'] == role and (r['method'] == m)))
            assert np.allclose(np.nanmean(V, axis=0), [float(b[j]) for j in ['foreground_mae', 'ssim', 'marker_auroc', 'marker_ap']], rtol=0, atol=1e-12)
            X.append(V)
        X = np.array(X)
        ok = np.isfinite(X[0, :, 2])
        assert (np.isfinite(X[:, :, 2:]) == ok[None, :, None]).all()
        keys = ['foreground_mae', 'ssim', 'AUROC', 'AP']
        for j, metric in enumerate(keys):
            q = np.isfinite(X[0, :, j])
            included = [i for k, f in zip(ks, q) if f for i in wells[k]]
            base = dict(assay=assay, split=role, metric=metric, wells=sum(q), groups=len(set(gs[q])), cells=len(included), positive=sum((int(d[0][i]['true_state']) for i in included)), interpretation='three groups: descriptive only' if assay == 'NF' else 'conditional on observed acquisition')
            for i, m in enumerate(methods):
                absolute.append(dict(**base, method=m, **interval(X[i, q, j], gs[q], original=True, macro=False)))
            for i, b in [(0, 1), (0, 2), (0, 5)] if assay == 'NF' else [(0, 1), (0, 2), (0, 3), (4, 3), (5, 3)]:
                for original in [True, False]:
                    pairs.append(dict(**base, method=methods[i], reference=methods[b], **interval(X[i, q, j] - X[b, q, j], gs[q], cfg['original_families'][assay], original, False)))
        if assay == 'GAMMA':
            v = X[0, ok, 2]
            distribution.append(dict(split=role, below=sum(v < 0.5), equal=sum(v == 0.5), above=sum(v > 0.5), minimum=v.min(), q1=np.quantile(v, 0.25), median=np.median(v), q3=np.quantile(v, 0.75), maximum=v.max(), omit_min=(v.sum() - v.min()) / (len(v) - 1), omit_max=(v.sum() - v.max()) / (len(v) - 1)))
            for k, f in zip(ks, X[0, :, 2]):
                individual.append(dict(split=role, well=k, AUROC=f, cells=len(wells[k]), positive=sum((int(d[0][i]['true_state']) for i in wells[k]))))
            cut = next((r['state_cutoff'] for r in json.loads((E / 'CONFIG.json').read_text())['assays'] if r['assay'] == assay))
            measured = np.array([float(d[0][k]['readout_true']) for k in a])
            for t, j, m in [(d[0], 'readout_true', 'measured')] + [(d[i], 'readout_pred', methods[i]) for i in range(len(d))]:
                p = np.array([float(t[k][j]) for k in a])
                r = dict(split=role, method=m, cells=len(p), min=p.min(), p05=np.quantile(p, 0.05), median=np.median(p), p95=np.quantile(p, 0.95), max=p.max(), sd=p.std(), negative_median=np.median(p[y == 0]), positive_median=np.median(p[y == 1]), zero=sum(p == 0), near_zero=sum(p <= 1 / 255), above=sum(p > cut), threshold=cut, under=sum(p < measured), all_zero_eligible_wells=sum((all((float(t[i][j]) == 0 for i in wells[k])) for k, f in zip(ks, ok) if f)))
                if m != 'measured':
                    im = z[m][[loc[k] for k in a]].astype(float)
                    r.update(pixel_zero=(im == 0).mean(), pixel_near_zero=(im <= 1 / 255).mean(), images_zero=sum(im.max((1, 2)) == 0), images_near_zero=sum(im.max((1, 2)) <= 1 / 255))
                diagnostics.append(r)
save('reconstruction_estimates', absolute)
save('reconstruction_comparisons', pairs)
save('fluorescence_distributions', diagnostics)
save('fluorescence_wells', individual)
save('fluorescence_ranking', distribution)
