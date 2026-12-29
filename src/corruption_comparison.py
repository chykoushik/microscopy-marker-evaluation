from fluorescence_diagnostics import *
R = asset(settings['corruption'])
protocol = json.loads((R / 'CONFIG.json').read_text())
raw = read(R, 'PER_WELL') + read(out, 'crop_wells')
meta = json.loads((E / 'GAMMA_cells.json').read_text())
summary = []
comparison = []
verified = []
for split in ['test', 'ood_test']:
    cells = defaultdict(list)
    for r in meta:
        if r['role'] == split:
            cells[r['well_id']].append(r)
    ws = sorted(cells)
    eligible = [k for k in ws if len(set((r['state'] for r in cells[k]))) == 2]
    g = [cells[k][0]['group'] for k in eligible]
    assert len(set(g)) == len(g)
    rows = [r for r in raw if r['role'] == split]
    methods = sorted(set((r['method'] for r in rows)))
    conditions = protocol['conditions']
    index = {(r['method'], r['condition'], int(r['seed']), r['well']): r for r in rows}
    assert len(index) == len(rows) == len(methods) * len(conditions) * len(ws) * len(protocol['seeds'])
    for r in rows:
        a = cells[r['well']]
        assert int(r['cells']) == len(a)
        if 'prevalence' in r:
            assert np.isclose(float(r['prevalence']), np.mean([m['state'] for m in a]))
    scope = dict(split=split, total_cells=sum(map(len, cells.values())), total_wells=len(ws), wells=len(g), groups=len(set(g)), cells=sum((len(cells[k]) for k in eligible)), positive=sum((r['state'] for k in eligible for r in cells[k])))
    selectors = {s: [i] for i, s in enumerate(conditions)}
    selectors['corrupted'] = list(range(1, len(conditions)))
    for family in ['blur', 'dropout', 'saturation', 'occlusion', 'boundary', 'severity_1', 'severity_2']:
        selectors[family] = [i for i, k in enumerate(conditions) if k.startswith(family) or (family.startswith('severity') and k.endswith(family[-1]))]
    for metric in ['ap', 'auroc']:
        v = np.array([[[np.mean([float(index[m, k, s, w][metric]) for s in protocol['seeds']]) for w in eligible] for k in conditions] for m in methods])
        assert np.isfinite(v).all()
        for condition, sel in selectors.items():
            vals = v[:, sel].mean(1)
            ref = vals[methods.index('RF_aug')]
            for j, m in enumerate(methods):
                a = vals[j]
                clean = v[j, 0]
                b = dict(**scope, condition=condition, method=m, metric=metric)
                summary.append(dict(**b, value=a.mean(), change=(a - clean).mean(), difference=(a - ref).mean()))
                if condition == 'corrupted' and metric == 'ap':
                    for r in read(R, 'SUMMARY'):
                        if r['method'] == m and r['role'] == split:
                            assert np.isclose(float(r['corrupted_ap']), a.mean(), atol=1e-12, rtol=0)
                            verified.append(dict(**b, original=r['corrupted_ap'], recovered=a.mean()))
                if condition in ['clean', 'corrupted'] or condition in conditions[1:]:
                    size = 2 * (len(methods) - 1 + (len(methods) if condition != 'clean' else 0))
                    if m != 'RF_aug':
                        comparison.append(dict(**b, reference='RF_aug', **interval(a - ref, g, size, macro=False)))
                    if condition != 'clean':
                        comparison.append(dict(**b, reference='own_clean', **interval(a - clean, g, size, macro=False)))
        print(split, metric)
save('corruption_summary', summary)
save('corruption_pairs', comparison)
save('corruption_agreement', verified)

