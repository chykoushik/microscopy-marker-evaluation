from common import *
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def families(names):
    area = ['DAPI.roisize']
    geometry = [n for n in names if n.startswith('DAPI.') and n.split('.')[1].startswith(('circularity', 'dist_', 'eccentricity', 'ellip_', 'gyration', 'irregularity', 'moment', 'perimeter', 'princ', 'skewness'))]
    intensity = [n for n in names if n.startswith(('DAPI.n_', 'DAPI.n2_')) and n.endswith(('avg', 'stddev'))]
    texture = [n for n in names if n.startswith('DAPI.h')]
    structural = [n for n in names if n.startswith('Cy5.')]
    f = dict(geometry=geometry, intensity=intensity, texture=texture, structural=structural)
    clean = [n for n in names if n.split('.')[1].startswith(('h1_', 'h2_', 'h4_', 'h8_', 'circularity', 'eccentricity', 'ellip_axis_ratio', 'dist_ratio', 'gyration_ratio', 'princ_gyration_ratio', 'n_avg', 'n_stddev', 'n2_avg', 'n2_stddev'))]
    d = dict(area=area, **f, **{'area_' + k: area + v for k, v in f.items()}, without_area=[n for n in names if n not in area], without_size=clean, area_residual=area + clean, complete=names)
    assert list(d) == cfg['features'] and all(d.values())
    return d


def design(X, names, tr, f):
    x = X.astype(float)
    x[~np.isfinite(x)] = np.nan
    x[:, 236] = np.log1p(x[:, 236])
    x = SimpleImputer(strategy='median', keep_empty_features=True).fit(x[tr]).transform(x)
    for k, cols in f.items():
        z = x[:, [names.index(a) for a in cols]].copy()
        if k == 'area_residual':
            u = np.column_stack([np.ones(len(z)), z[:, 0], z[:, 0] ** 2])
            z[:, 1:] -= u @ np.linalg.lstsq(u[tr], z[tr, 1:], rcond=None)[0]
        yield (k, StandardScaler().fit(z[tr]).transform(z))


def weights(rows):
    a = Counter((r['well'] for r in rows))
    w = np.array([1 / a[r['well']] for r in rows])
    return w / w.mean()


def aggregate(rows, y, scores, info, train, n, ref='area', mask=None):
    wells = defaultdict(list)
    for i, r in enumerate(rows):
        if mask is None or mask[i]:
            wells[r['well']].append(i)
    keys = sorted(wells)
    v = []
    counts = []
    gr = []
    detail = []
    for w in keys:
        ix = wells[w]
        r = rows[ix[0]]
        gr.append(r['group'])
        counts.append([len(ix), int(sum(y[ix]))])
        v.append([metrics(y[ix], p[ix]) for p in scores.values()])
        for name, (au, ap) in zip(scores, v[-1]):
            detail.append(dict(**info, configuration=name, well=w, group=r['group'], plate=r['plate'], line=r['line'], treatment=r['treatment'], cells=len(ix), positives=counts[-1][1], AUROC=au, AP=ap))
    v = np.array(v)
    ok = np.isfinite(v[:, 0, 0])
    assert np.array_equal(np.isfinite(v).all((1, 2)), ok)
    g = np.array(gr)[ok]
    c = np.array(counts)
    b = list(scores).index(ref)
    base = dict(**info, **train, test_wells=len(keys), test_cells=c[:, 0].sum(), test_positive=c[:, 1].sum(), prevalence=c[:, 1].sum() / c[:, 0].sum(), eligible_wells=sum(ok), groups=len(set(g)), cells=c[ok, 0].sum(), positive=c[ok, 1].sum())
    summary = []
    for i, name in enumerate(scores):
        for j, metric in enumerate(['AUROC', 'AP']):
            x = v[ok, i, j]
            r = dict(**base, configuration=name, metric=metric, reference=ref)
            if len(g):
                absolute = interval(x, g)
                r.update(value=absolute['estimate'], value_low=absolute.get('low'), value_high=absolute.get('high'))
                if i != b:
                    r.update(interval(x - v[ok, b, j], g, n))
            summary.append(r)
    return (summary, detail)


def fit(cells, X, names, tag, tr, te, targets, configs):
    train = [r for r, t in zip(cells, tr) if t]
    test = [r for r, t in zip(cells, te) if t]
    assert not set((r['well'] for r in train)) & set((r['well'] for r in test))
    wt = weights(train)
    pred = defaultdict(dict)
    ss = []
    ww = []
    for k, z in design(X, names, tr, configs):
        for method, cls in [('forest', RandomForestClassifier), ('boosting', HistGradientBoostingClassifier), ('logistic', LogisticRegression)]:
            fitted = {}
            for endpoint, y in targets.items():
                a = y[tr].tobytes()
                if a not in fitted:
                    model = cls(**cfg['models'][method], random_state=cfg['seed']).fit(z[tr], y[tr], sample_weight=wt)
                    fitted[a] = model.predict_proba(z[te])[:, 1]
                pred[endpoint, method][k] = fitted[a]
        print(tag, k, flush=True)
    for (endpoint, method), scores in pred.items():
        y = targets[endpoint]
        yy = y[te]
        counts = dict(train_cells=len(train), train_wells=len(set((r['well'] for r in train))), train_positive=int(sum(y[tr])))
        for r, l in zip(test, yy):
            r['truth_' + endpoint] = int(l)
        for k, p in scores.items():
            for r, val in zip(test, p):
                r[endpoint + '_' + method + '_' + k] = val
        info = dict(cohort=tag, endpoint=endpoint, model=method, band='all')
        s, w = aggregate(test, yy, scores, info, counts, 2 * (len(scores) - 1))
        ss += s
        ww += w
        if tag == 'morphology' and endpoint == 'spots':
            cut = np.median([r['area'] for r in train])
            small = np.array([r['area'] <= cut for r in test])
            sub = {k: scores[k] for k in ['area', 'area_residual', 'complete']}
            for band, mask in [('lower', small), ('upper', ~small)]:
                s, w = aggregate(test, yy, sub, dict(info, band=band, median=cut), counts, 8, mask=mask)
                ss += s
                ww += w
    save(tag + '_predictions', test)
    save(tag + '_estimates', ss)
    save(tag + '_wells', ww)


def main():
    cells, X, names = flatten(load())
    f = families(names)
    dump('feature_names', f)

    def col(k):
        return np.array([r.get(k, 0) for r in cells])
    tr = col('role') == 'train'
    te = col('role') == 'test'
    y = col('high')
    lines = col('line')
    cut = np.quantile(col('density')[tr], cfg['density_quantile'])
    dump('density_threshold', dict(value=cut, quantile=cfg['density_quantile'], training_cells=int(sum(tr))))
    fit([r.copy() for r in cells], X, names, 'morphology', tr, te, dict(spots=y, density=(col('density') > cut).astype(int)), f)
    selected = {k: f[k] for k in ['area', 'geometry', 'intensity', 'texture', 'structural', 'without_size', 'area_residual', 'complete']}
    for source, target in [('MDA231', 'MDA468'), ('MDA468', 'MDA231')]:
        cutoff = 19 if source == 'MDA231' else 21
        fit([dict(r, source=source, target=target) for r in cells], X, names, source + '_to_' + target, tr & (lines == source), te & (lines == target), dict(spots=y, source_cut=(col('count') > cutoff).astype(int)), selected)
    matched = np.array(['bright' in r for r in cells])
    save('matched_cells', [dict(r, **dict(zip(names, x))) for x, r in zip(X, cells) if 'bright' in r])
    for role in ['test', 'ood_test']:
        fit([r.copy() for r in cells], X, names, 'matched_' + role, tr & matched, np.array([r.get('image_role') == role for r in cells]), dict(spots=y, fluorescence=col('bright')), {k: f[k] for k in ['area', 'without_size', 'area_residual', 'complete']})
if __name__ == '__main__':
    main()
