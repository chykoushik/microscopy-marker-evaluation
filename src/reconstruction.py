from fluorescence_diagnostics import *
from microscopy_network import SmallUNet, torch
from scipy.stats import rankdata, kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from skimage.metrics import structural_similarity
torch.set_num_threads(1)
stats = []
pairs = []
scores = []
spatial = []
assocs = []
ranks = []
assets = []
ranges = []
targets = []
hist = read(E, 'RECONSTRUCTION_CELLS')
arch = json.loads((E / 'CONFIG.json').read_text())
dump('reconstruction_parameters', dict(original=arch, architecture='SmallUNet 8 16 32 sigmoid', selection='whole crop validation MAE', optimizer='Adam', weights='inverse training well size', original_loss='mean absolute error times 1+2*cell'))


def correlate(scope, data, links):
    for l, r in links:
        a, b = (data[l], data[r])
        if len(a) < 3 or not np.ptp(a) or (not np.ptp(b)):
            continue
        assocs.append(dict(**scope, left=l, right=r, n=len(a), pearson=np.corrcoef(a, b)[0, 1], spearman=np.corrcoef(rankdata(a), rankdata(b))[0, 1], tau=kendalltau(a, b).statistic))
for assay in ['NF', 'GAMMA']:
    meta, x, n, c, f, y, t = dataset(assay)
    role = np.array([r['role'] for r in meta])
    tr = role == 'train'
    archive = np.load(E / (assay + '_RECONSTRUCTIONS.npz'))
    ix = archive['indices']
    assert np.array_equal(archive['original'], x[ix])
    for kind, seeds in [('reconstruction', [200, 201]), ('dapi', [200]), ('structural', [200])]:
        for seed in seeds:
            file = E / f'{assay}_{kind}_{seed}.pt'
            model = torch.load(file, map_location='cpu', weights_only=True)
            SmallUNet(model['inputs'], 1).load_state_dict(model['state_dict'])
            for k, rr in [('training_ids', 'train'), ('validation_ids', 'validation')]:
                assert model[k] == [m['id'] for m in meta if m['role'] == rr]
            h = [r for r in read(E, 'TRAINING_HISTORY') if r['assay'] == assay and r['kind'] == kind and (int(r['seed']) == seed)]
            best = min(h, key=lambda r: float(r['validation'])) if h else {'epoch': None}
            assets.append(dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(), epoch=best['epoch'], validation=model['best_validation'], epochs=model['epochs']))
    if assay == 'NF' and '--fit-morphology' not in sys.argv:
        saved=key([row for row in read(out,'image_scores') if row['assay']=='NF'],'id')
        morphology=np.full(len(meta),np.nan)
        for i in np.flatnonzero(np.isin(role,['test','ood_test'])):
            row=saved[meta[i]['id']]
            assert row['split']==role[i] and int(row['state'])==y[i]
            morphology[i]=float(row['morphology'])
    elif assay == 'NF':
        from corrupted_features import descriptor
        z = descriptor(x, n, c)
        scaler = StandardScaler().fit(z[tr])
        trainw = Counter((meta[i]['well_id'] for i in np.flatnonzero(tr)))
        weight = np.array([1 / trainw[meta[i]['well_id']] for i in np.flatnonzero(tr)])
        model = LogisticRegression(C=0.3, class_weight='balanced', max_iter=1500, random_state=719).fit(scaler.transform(z[tr]), y[tr], sample_weight=weight / weight.mean())
        morphology = model.predict_proba(scaler.transform(z))[:, 1]
    else:
        new = np.load(out / 'loss_reconstructions.npz')
        assert list(new['ids']) == [meta[i]['id'] for i in new['indices']]
        matched = key(read(out, 'matched_cells'), 'object')
    for split in ['test', 'ood_test']:
        idx = np.flatnonzero(role == split)
        truth = y[idx]
        well = np.array([meta[i]['well_id'] for i in idx])
        ws = sorted(set(well))
        group = np.array([meta[idx[np.flatnonzero(well == w)[0]]]['group'] for w in ws])
        ids = [meta[i]['id'] for i in idx]
        base = dict(assay=assay, split=split)

        def mean(a, m):
            return (a * m).sum((1, 2)) / m.sum((1, 2))
        area = n[idx].sum((1, 2))
        data = dict(area=area, measured=t[idx], nuclear=mean(x[idx, 1], n[idx]), cyto=mean(x[idx, 1], c[idx]), structure_n=mean(x[idx, 2], n[idx]), structure_c=mean(x[idx, 2], c[idx]))
        sp = {}
        pred = {}
        for name in ['unet', 'zero', 'copy_structural', 'nearest_structural', 'unet_dapi', 'unet_structural']:
            lookup = key([r for r in hist if r['assay'] == assay and r['role'] == split and (r['method'] == name)], 'id')
            assert set(lookup) == set(ids) and all((int(lookup[k]['true_state']) == truth[j] and float(lookup[k]['readout_true']) == t[idx[j]] for j, k in enumerate(ids)))
            pred[name] = np.array([float(lookup[k]['readout_pred']) for k in ids])
            sp[name] = np.array([[float(lookup[k][m]) for m in ['foreground_mae', 'ssim']] for k in ids])
        im = archive['unet'][role[ix] == split].astype('f')
        data.update(recon_n=mean(im, n[idx]), recon_c=mean(im, c[idx]))
        if assay == 'NF':
            dn = mean(x[idx, 0], n[idx])
            dc = mean(x[idx, 0], c[idx])
            direct = dict(morphology=morphology[idx], area=area, DAPI_ratio=np.log((dn + 0.0001) / (dc + 0.0001)), structure_n=data['structure_n'], structure_c=data['structure_c'])
            links = [('unet', 'copy_structural'), ('structure_n', 'nuclear'), ('structure_c', 'cyto'), ('recon_n', 'nuclear'), ('recon_c', 'cyto'), ('area', 'structure_n'), ('area', 'nuclear'), ('area', 'measured'), ('area', 'unet'), ('structure_n', 'measured')]
        else:
            extra = key(read(out, 'matched_' + split + '_predictions'), 'object')
            assert set(extra) == set(ids) and all((int(extra[k]['truth_fluorescence']) == truth[j] and extra[k]['well'] == well[j] for j, k in enumerate(ids)))
            direct = {k: np.array([float(extra[i][k]) for i in ids]) for k in extra[ids[0]] if k.startswith('fluorescence_') and k.endswith(('_area', '_complete'))}
            count = np.array([float(matched[k]['count']) for k in ids])
            data.update(area=np.array([float(matched[k]['area']) for k in ids]), count=count)
            links = [('area', 'count'), ('area', 'measured'), ('count', 'measured'), ('count', 'unet'), ('area', 'unet')]
            for name in settings['losses']:
                image = new[name][role[new['indices']] == split]
                pred[name] = mean(image, n[idx])
                sp[name] = np.array([[abs(p - x[i, 1])[f[i]].mean(), structural_similarity(p, x[i, 1], data_range=1)] for p, i in zip(image, idx)])
        pred.update(direct)
        data.update(pred)
        links.extend([('measured', k) for k in sp if k != 'zero'])
        for k, v in data.items():
            ranges.append(dict(**base, variable=k, **summary(v)))
        correlate(dict(**base, well='pooled'), data, links)
        for j, k in enumerate(ids):
            row = dict(**base, id=k, well=well[j], group=meta[idx[j]]['group'], state=truth[j])
            scores.append(dict(**row, **{a: b[j] for a, b in data.items()}))
            for name, val in sp.items():
                spatial.append(dict(**row, method=name, foreground_mae=val[j, 0], ssim=val[j, 1], absolute_readout_error=abs(pred[name][j] - t[idx[j]])))
        V = defaultdict(list)
        common = []
        for w in ws:
            q = well == w
            correlate(dict(**base, well=w), {k: v[q] for k, v in data.items()}, links)
            common.append(assay == 'NF' or len({extra[k]['truth_spots'] for k, b in zip(ids, q) if b}) == 2)
            for name, p in pred.items():
                values = metrics(truth[q], p[q])
                if name in sp:
                    values.extend([*sp[name][q].mean(0), abs(p[q] - t[idx[q]]).mean()])
                V[name].append(values)
            if assay == 'NF':
                a, b = (pred['unet'][q], pred['copy_structural'][q])
                ranks.append(dict(**base, well=w, identical=np.array_equal(rankdata(a), rankdata(b)), spearman=np.corrcoef(rankdata(a), rankdata(b))[0, 1], tau=kendalltau(a, b).statistic, delta_auc=V['unet'][-1][0] - V['copy_structural'][-1][0], delta_ap=V['unet'][-1][1] - V['copy_structural'][-1][1]))
        V = {k: np.array(v) for k, v in V.items()}
        for name, v in V.items():
            if name in sp:
                good = np.isfinite(v[:, 0])
                correlate(dict(**base, well='well_means_' + name), dict(auc=v[good, 0], ap=v[good, 1], mae=v[good, 2], ssim=v[good, 3]), [('mae', 'auc'), ('ssim', 'auc'), ('mae', 'ap')])
        for subset in ['endpoint', 'common'] if assay == 'GAMMA' else ['endpoint']:
            for j, metric in enumerate(['AUROC', 'AP', 'foreground_mae', 'ssim', 'readout_mae']):
                if subset == 'common' and j > 1:
                    continue
                ok = np.isfinite(V['unet'][:, j]) & (np.array(common) if subset == 'common' else True)
                q = np.isin(well, np.array(ws)[ok])
                b = dict(**base, subset=subset, metric=metric, wells=sum(ok), groups=len(set(group[ok])), cells=sum(q), positive=sum(truth[q]), interpretation='descriptive only' if assay == 'NF' else 'retrospective')
                for name, v in V.items():
                    if v.shape[1] <= j:
                        continue
                    a = v[ok, j]
                    g = group[ok]
                    stats.append(dict(**b, method=name, **interval(a, g, macro=False)))
                    if name == 'unet':
                        continue
                    family = len(direct) * 2 if name in direct else 10 if name in settings['losses'] else 25
                    pairs.append(dict(**b, method=name, reference='unet', **interval(a - V['unet'][ok, j], g, family, macro=False)))
save('image_scores', scores)
save('spatial_errors', spatial)
save('image_associations', assocs)
save('structural_ranks', ranks)
save('image_comparisons', pairs)
save('image_estimates', stats)
save('image_ranges', ranges)
save('image_checkpoints', assets)


