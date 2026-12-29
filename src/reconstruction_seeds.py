from fluorescence_diagnostics import *
from microscopy_network import SmallUNet, torch, predict
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
records = []
checks = []
cellrows = []
for assay in ['NF', 'GAMMA']:
    meta, x, n, c, f, y, t = dataset(assay)
    hist = np.load(E / (assay + '_RECONSTRUCTIONS.npz'))
    idx = hist['indices']
    roles = np.array([meta[i]['role'] for i in idx])
    z = np.load(E / (assay + '_images.npz'))['descriptor']
    tr = np.array([i for i, r in enumerate(meta) if r['role'] == 'train'])
    z = StandardScaler().fit(z[tr]).transform(z)
    nearest = tr[cdist(z[idx], z[tr]).argmin(1)]
    assert np.array_equal(hist['nearest_structural'], x[nearest, 1]) and np.array_equal(hist['copy_structural'], x[idx, 2]) and (not hist['zero'].any())
    for kind in ['reconstruction', 'dapi', 'structural'] + (settings['losses'] if assay == 'GAMMA' else []):
        channels = [0] if kind == 'dapi' else [2] if kind == 'structural' else [0, 2]
        new = kind in settings['losses']
        ix = idx[roles != 'validation'] if new else idx
        xx = np.concatenate([x[:, channels], n[:, None], c[:, None]], 1)
        predictions = []
        for seed in settings['seeds'] if len(channels) == 2 else [200]:
            file = out / f'{kind}_loss_{seed}.pt' if new else E / f'{assay}_{kind}_{seed}.pt'
            model = SmallUNet(xx.shape[1], 1)
            model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True)['state_dict'])
            if new:
                p = predict(model, xx[ix])[:, 0]
            else:
                p = predict(model.to('cuda' if torch.cuda.is_available() else 'cpu'), xx)[:, 0][ix]
            predictions.append(p)
            a = (p * n[ix]).sum((1, 2)) / n[ix].sum((1, 2))
            if assay == 'NF':
                a = np.log((a + 0.0001) / ((p * c[ix]).sum((1, 2)) / c[ix].sum((1, 2)) + 0.0001))
            for j, i in enumerate(ix):
                cellrows.append(dict(assay=assay, kind=kind, seed=seed, split=meta[i]['role'], id=meta[i]['id'], well=meta[i]['well_id'], state=y[i], score=a[j]))
            for role in ['test', 'ood_test']:
                w = np.array([meta[i]['well_id'] for i in ix])
                q = np.array([meta[i]['role'] == role for i in ix])
                v = np.array([metrics(y[ix][w == k], a[w == k]) for k in sorted(set(w[q]))])
                records.append(dict(assay=assay, kind=kind, seed=seed, split=role, AUROC=np.nanmean(v[:, 0]), AP=np.nanmean(v[:, 1]), **summary(a[q])))
        keyname = 'unet' if kind == 'reconstruction' else 'unet_' + kind
        saved = np.load(out / 'loss_reconstructions.npz')[kind] if new else hist[keyname]
        delta = abs(saved.astype(float) - np.mean(predictions, 0).astype(saved.dtype))
        checks.append(dict(assay=assay, kind=kind, max_error=delta.max(), fraction_different=(delta != 0).mean()))
save('seed_discrimination', records)
save('seed_scores', cellrows)
save('checkpoint_agreement', checks)
