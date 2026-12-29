from feature_ablation import *
from scipy.stats import rankdata
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
cells, X, names = flatten(load())


def col(k):
    return np.array([r.get(k, np.nan) for r in cells])
a = col('area')
c = col('count')
w = col('well')
g = col('group')
line = col('line')
role = col('role')
tr = role == 'train'
te = role == 'test'
matched = np.isfinite(col('intensity'))
control = col('treatment') == 'DMSO'
quant = []
corr = []
macro = []
gaps = []


def record(scope, idx, individual=False):
    base = dict(scope=scope, cells=sum(idx), positive=sum(col('high')[idx]), wells=len(set(w[idx])), groups=len(set(g[idx])))
    for label, q in [('all', idx), ('low', idx & (col('high') == 0)), ('high', idx & (col('high') == 1))]:
        for name in ['area', 'count', 'density', 'intensity']:
            v = col(name)[q]
            v = v[np.isfinite(v)]
            if len(v):
                quant.append(dict(**base, state=label, variable=name, n=len(v), mean=v.mean(), variance=v.var(), zero=sum(v == 0), minimum=v.min(), q1=np.quantile(v, 0.25), median=np.median(v), q3=np.quantile(v, 0.75), maximum=v.max()))
    units = [idx & (w == k) for k in sorted(set(w[idx]))]
    for x, y in [('area', 'count'), ('area', 'density'), ('area', 'intensity'), ('count', 'intensity')]:
        u = col(x)
        v = col(y)
        if not np.isfinite(v[idx]).all():
            continue

        def stats(m):
            l = u[m]
            r = v[m]
            if len(l) < 3 or not np.ptp(l) or (not np.ptp(r)):
                return [np.nan] * 2
            return [np.corrcoef(l, r)[0, 1], np.corrcoef(rankdata(l), rankdata(r))[0, 1]]
        p, s = stats(idx)
        corr.append(dict(**base, x=x, y=y, Pearson=p, Spearman=s))
        if individual:
            continue
        values = np.array([stats(m) for m in units])
        ok = np.isfinite(values[:, 0])
        if ok.any():
            groups = [g[m][0] for m, f in zip(units, ok) if f]
            for j, name in enumerate(['Pearson', 'Spearman']):
                macro.append(dict(**base, x=x, y=y, statistic=name, eligible_wells=sum(ok), eligible_groups=len(set(groups)), eligible_cells=sum((sum(m) for m, f in zip(units, ok) if f)), **interval(values[ok, j], groups)))
    hi = col('high') == 1
    ds = [(np.median(a[m & hi]) - np.median(a[m & ~hi]), g[m][0]) for m in units if any(m & hi) and any(m & ~hi)]
    if ds:
        delta, groups = zip(*ds)
        gaps.append(dict(**base, eligible_wells=len(ds), eligible_groups=len(set(groups)), larger=sum(np.array(delta) > 0), **interval(delta, groups)))
for keyname, mask in [('all', a > 0), ('controls', control), ('train', tr), ('test', te), ('matched', matched)] + [(s, line == s) for s in sorted(set(line))] + [('matched_' + s, col('image_role') == s) for s in ['train', 'validation', 'test', 'ood_test']]:
    record(keyname, mask)
for k in sorted(set(w)):
    record('well_' + k, w == k, True)
for k in sorted(set(g)):
    record('group_' + k, g == k, True)
for k in sorted(set(w[matched])):
    record('matched_well_' + k, (w == k) & matched, True)
save('distributions', quant)
save('pooled_associations', corr)
save('within_well_associations', macro)
save('area_median_differences', gaps)
train = [r for r in cells if r['role'] == 'train']
test = [r for r in cells if r['role'] == 'test']
weight = weights(train)
exposure = a / np.average(a[tr], weights=weight)
pred = {'offset': exposure * np.average(c[tr], weights=weight)}
f = families(names)
diagnostics = []
for k, z in design(X, names, tr, {n: f[n] for n in ['area', 'without_size', 'area_residual', 'complete']}):
    for offset in [False, True] if k == 'area' else [True]:
        e = exposure if offset else np.ones(len(a))
        name = ('offset_' if offset else 'covariate_') + k
        model = PoissonRegressor(alpha=1, max_iter=1000).fit(z[tr], c[tr] / e[tr], sample_weight=weight * e[tr])
        pred[name] = e * model.predict(z)
for name, p in pred.items():
    assert np.isfinite(p).all() and (p > 0).all()
    for part, mask in [('train', tr), ('test', te)]:
        diagnostics.append(dict(model=name, split=part, cells=sum(mask), wells=len(set(w[mask])), mean=c[mask].mean(), variance=c[mask].var(), zero=(c[mask] == 0).mean(), expected_zero=np.exp(-p[mask]).mean(), pearson_mean_square=np.mean((c[mask] - p[mask]) ** 2 / p[mask]), max_prediction=p[mask].max()))
    for r, v in zip(test, p[te]):
        r[name] = v
save('count_predictions', test)
save('count_diagnostics', diagnostics)
detail = []
summary = []
for well in sorted(set(w[te])):
    ix = w == well
    for name, p in pred.items():
        detail.append(dict(well=well, group=g[ix][0], cells=sum(ix), model=name, MAE=np.abs(c[ix] - p[ix]).mean(), deviance=mean_poisson_deviance(c[ix], p[ix])))
for metric in ['MAE', 'deviance']:
    scores = np.array([[r[metric] for r in detail if r['model'] == k] for k in pred])
    groups = [r['group'] for r in detail if r['model'] == 'offset']
    for i, k in enumerate(pred):
        value = interval(scores[i], groups)
        for b in [0, 2]:
            if i == b:
                continue
            summary.append(dict(metric=metric, model=k, reference=list(pred)[b], wells=len(groups), groups=len(set(groups)), cells=sum(te), value=value['estimate'], value_low=value['low'], value_high=value['high'], **interval(scores[i] - scores[b], groups, 20)))
save('count_wells', detail)
save('count_estimates', summary)
