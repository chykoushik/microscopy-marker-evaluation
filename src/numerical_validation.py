from common import *
from sklearn.metrics import roc_auc_score, average_precision_score
assert all((r['match'] == 'True' for r in read(out, 'transfer_agreement')))
for f in ['marker_comparisons', 'reconstruction_comparisons']:
    rows = read(out, f)
    for r in rows:
        assert float(r['adjusted_low']) <= float(r['low']) <= float(r['high']) <= float(r['adjusted_high'])
    assert Counter((int(r['draws']) for r in rows)) == {n: len(rows) // 2 for n in (cfg['draws'], cfg['original_draws'])}
for tag in ['morphology', 'matched_test', 'matched_ood_test', 'MDA231_to_MDA468', 'MDA468_to_MDA231']:
    rows = read(out, tag + '_predictions')
    assert len(key(rows, 'cell')) == len(rows)
    assert all((r['role'] == 'test' for r in rows))
    wells = read(out, tag + '_wells')
    for s in read(out, tag + '_estimates'):
        d = defaultdict(list)
        for r in wells:
            if all((r[j] == s[j] for j in ('model', 'configuration', 'endpoint', 'band'))) and np.isfinite(float(r[s['metric']])):
                d[r['group']].append(float(r[s['metric']]))
        assert len(d) == int(s['groups'])
        if d:
            assert abs(np.mean([np.mean(v) for v in d.values()]) - float(s['value'])) < 1e-12
    for w in set((r['well'] for r in rows)):
        a = [r for r in rows if r['well'] == w]
        y = [int(r['high']) for r in a]
        p = [float(r['spots_forest_complete']) for r in a]
        if len(set(y)) == 2:
            assert np.allclose(metrics(y, p), [roc_auc_score(y, p), average_precision_score(y, p)], atol=1e-12, rtol=0)
matched = read(out, 'matched_cells')
cut = next((m['state_cutoff'] for m in json.loads((E / 'CONFIG.json').read_text())['assays'] if m['assay'] == 'GAMMA'))
assert all((int(r['bright']) == (float(r['intensity']) > cut) for r in matched))
assert np.isclose(cut, np.quantile([float(r['intensity']) for r in matched if r['role'] == 'train' and r['treatment'] == 'DMSO'], 0.95))
assert all((float(r['area']) > 0 and float(r['count']) / float(r['area']) == float(r['density']) for r in matched))
print('Numerical checks passed')
