from feature_ablation import *
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
from evaluation.missing_marker import Predictor, masks
from evaluation.missing_marker_data import Channels
import torch
torch.set_num_threads(1)
wells = load()
cells, _, _ = flatten(wells)
historical = read(M, 'CELL_LINE_TRANSFER')
summary = []
wellrows = []
predictions = []
checks = []
for source, target in [('MDA231', 'MDA468'), ('MDA468', 'MDA231')]:
    tag = source + '_to_' + target
    own = [w for w in wells if w['context'] == source and w['role'] in ['train', 'calibration']]
    tr = [w for w in own if w['role'] == 'train']
    cal = [w for w in own if w['role'] == 'calibration']
    targetw = [w for w in wells if w['context'] == target and w['role'] == 'test']
    rows = [dict(r, source=source, target=target, source_plate=tr[0]['plate']) for r in cells if r['line'] == target and r['role'] == 'test']
    X = lambda a: np.log1p(np.concatenate([w['cells'][:, 236:237] for w in a]))
    Y = lambda a: np.concatenate([w['target'] for w in a])
    W = lambda a: weights([r for r in cells if r['well'] in {w['id'] for w in a}])
    area = LogisticRegression(C=0.3, class_weight='balanced', random_state=719).fit(X(tr), Y(tr), sample_weight=W(tr))
    platt = LogisticRegression(C=1.0, random_state=719).fit(area.decision_function(X(cal))[:, None], Y(cal), sample_weight=W(cal))
    base = platt.predict_proba(area.decision_function(X(targetw))[:, None])[:, 1]
    models = {}
    for name in ['count_tail', 'marker_regression']:
        models[name] = pickle.loads((M / 'stress_models' / (tag + '_' + name + '.pkl')).read_bytes())
    for name in ['MMSL', 'random_forest', 'gradient_boosting', 'logistic']:
        p = Predictor().fit(own, Channels().fit(own), name)
        p.calibrate(own)
        models[name] = p
    for p in models.values():
        assert set(p.fit_ids) == set(p.frame.fit_ids) == {w['id'] for w in tr}
        assert set(p.calibration_ids) == {w['id'] for w in cal}
    for endpoint in ['spots', 'source_cut']:
        cutoff = (targetw if endpoint == 'spots' else tr)[0]['cutoff']
        y = np.array([int(r['count'] > cutoff) for r in rows])
        scores = {'area': base}
        for name, p in models.items():
            for mask in masks(2):
                code = ''.join((str(int(v)) for v in mask))
                keyname = name + '_' + code
                values = []
                for w in targetw:
                    score = p.predict(w['cells'], mask, cutoff)[0]
                    values.extend(score)
                    if endpoint == 'spots' and name in ['count_tail', 'marker_regression']:
                        old, = [r for r in historical if r['source_line'] == source and r['method'] == name and (r['well'] == w['id']) and (r['mask'] == code)]
                        for metric, new in zip(['AUROC', 'AP'], metrics(w['target'], score)):
                            prior = float(old[metric] or 'nan')
                            checks.append(dict(source=source, target=target, method=name, mask=code, well=w['id'], metric=metric, original=prior, recovered=new, match=np.isclose(prior, new, atol=1e-12, rtol=0, equal_nan=True)))
                scores[keyname] = np.array(values)
        for i, r in enumerate(rows):
            r['truth_' + endpoint] = y[i]
            for k, v in scores.items():
                r[endpoint + '_' + k] = v[i]
        counts = dict(train_cells=len(Y(tr)), train_positive=sum(Y(tr)), train_wells=len(tr), calibration_cells=len(Y(cal)), calibration_wells=len(cal))
        s, w = aggregate(rows, y, scores, dict(source=source, target=target, endpoint=endpoint, cutoff=cutoff, source_plate=tr[0]['plate'], target_plate=targetw[0]['plate']), counts, 2 * (len(scores) - 1))
        summary += s
        wellrows += w
    predictions += rows
save('transfer_predictions', predictions)
save('transfer_estimates', summary)
save('transfer_wells', wellrows)
save('transfer_agreement', checks)
print(Counter((r['match'] for r in checks)))
