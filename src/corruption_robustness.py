from fluorescence_diagnostics import *
from corrupted_features import corrupt, ndi
from skimage.filters import threshold_otsu
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
R = asset(settings['corruption'])
protocol = json.loads((R / 'CONFIG.json').read_text())
meta, x, n, c, f, y, t = dataset('GAMMA')
roles = np.array([r['role'] for r in meta])
wells = np.array([r['well_id'] for r in meta])
tr = np.flatnonzero(roles == 'train')
test = np.flatnonzero(np.isin(roles, ['test', 'ood_test']))
weight = np.array([1 / sum(wells[tr] == wells[i]) for i in tr])
weight /= weight.mean()
names = ['log_area', 'sd_x', 'sd_y', 'extent', 'axis_ratio', 'boundary_length', 'circularity'] + [ch + '_' + s for ch in ['DAPI', 'Cy5'] for s in ['mean', 'sd', 'q10', 'median', 'q90']]


def measure(im, mask):
    yy, xx = np.where(mask)
    area = len(xx)
    if area < 30:
        return [np.nan] * len(names)
    perimeter = (mask & ~ndi.binary_erosion(mask)).sum()
    ev = np.linalg.eigvalsh(np.cov(xx, yy))
    row = [np.log1p(area), xx.std(), yy.std(), area / ((np.ptp(xx) + 1) * (np.ptp(yy) + 1)), np.sqrt(max(ev[0], 0) / ev[1]), perimeter, 4 * np.pi * area / perimeter ** 2]
    for ch in [0, 2]:
        v = im[ch][mask]
        row.extend([v.mean(), v.std(), *np.quantile(v, [0.1, 0.5, 0.9])])
    return row


def segment(im):
    smooth = ndi.gaussian_filter(im, 1)
    labels, _ = ndi.label(smooth > threshold_otsu(smooth))
    label = labels[32, 32]
    return labels == label if label else np.zeros_like(labels, bool)
records = []
coverage = []
preds = []
models = {}
methods = {'area': 1, 'geometry': 7, 'forest': 17, 'boosting': 17}
dump('crop_measurements', dict(names=names, columns=methods, imputation='training median per feature', mask_methods=['fixed', 'segmented'], historical=protocol))
for seed in protocol['seeds']:
    which = np.random.default_rng(seed).integers(0, 2, len(y))
    for cond in protocol['conditions']:
        im, nn = (x, n) if cond == 'clean' else corrupt(x, n, c, cond[:-2], int(cond[-1]), which)[:2]
        assert np.array_equal(im[:, 1], x[:, 1])
        masks = np.stack([segment(v) for v in im[:, 0]])
        if cond.startswith('boundary'):
            masks = np.stack([ndi.binary_dilation(m, iterations=1 if cond.endswith('1') else 3) if m.sum() >= 30 else m for m in masks])
        for mode, mask in [('fixed', nn), ('segmented', masks)]:
            z = np.array([measure(v, m) for v, m in zip(im, mask)])
            dice = 2 * (mask & n).sum((1, 2)) / (mask.sum((1, 2)) + n.sum((1, 2)))
            valid = np.isfinite(z).all(1)
            for role in ['train', 'validation', 'test', 'ood_test']:
                ii = roles == role
                coverage.append(dict(seed=seed, condition=cond, mode=mode, split=role, cells=sum(ii), measured=sum(valid[ii]), failed=sum(~valid[ii]), coverage=valid[ii].mean(), mean_dice=dice[ii].mean()))
            for method, length in methods.items():
                label = mode + '_' + method
                data = z[:, :length]
                if cond == 'clean':
                    imp = SimpleImputer(strategy='median').fit(data[tr])
                    sc = StandardScaler().fit(imp.transform(data[tr]))
                    clf = LogisticRegression(C=0.3, class_weight='balanced', max_iter=1500, random_state=seed) if method in ['area', 'geometry'] else RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=3, n_jobs=1, random_state=seed) if method == 'forest' else HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, l2_regularization=1, random_state=seed)
                    clf.fit(sc.transform(imp.transform(data[tr])), y[tr], sample_weight=weight)
                    models[label] = (imp, sc, clf)
                imp, sc, clf = models[label]
                p = clf.predict_proba(sc.transform(imp.transform(data)))[:, 1]
                for i in test:
                    preds.append(dict(id=meta[i]['id'], well=wells[i], role=roles[i], seed=seed, method=label, condition=cond, channel='none' if cond == 'clean' else 'mask' if cond.startswith('boundary') else ['DAPI', 'Cy5'][which[i]], truth=y[i], measured=valid[i], score=p[i]))
                for well in sorted(set(wells[test])):
                    ii = np.flatnonzero(wells == well)
                    au, ap = metrics(y[ii], p[ii])
                    records.append(dict(seed=seed, method=label, condition=cond, role=roles[ii[0]], well=well, ap=ap, auroc=au, cells=len(ii)))
        print(seed, cond)
save('crop_coverage', coverage)
save('crop_scores', preds)
save('crop_wells', records)

