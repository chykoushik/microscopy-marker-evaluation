from feature_ablation import *
rows = read(out, 'morphology_predictions')
base = key(read(out, 'nuclear_area_predictions'), 'cell')
assert len(rows) == len(base)
for r in rows:
    b = base[r['cell']]
    assert all((b[k] == r[k] for k in ['well', 'object', 'group', 'high', 'area', 'count', 'plate']))
scores = {'area': np.array([float(base[r['cell']]['area_score']) for r in rows])}
for m in cfg['models']:
    for k in cfg['features']:
        name = m + '_' + k
        scores[name] = np.array([float(r['spots_' + name]) for r in rows])
y = np.array([int(r['high']) for r in rows])
s, w = aggregate(rows, y, scores, dict(endpoint='spots', reference_type='recovered logistic area'), {}, 2 * (len(scores) - 1))
save('area_reference_estimates', s)
