from feature_ablation import *
summary = []
details = []
support = []
for tag in ['matched_test', 'matched_ood_test']:
    rows = read(out, tag + '_predictions')
    labels = {k: np.array([int(r['truth_' + k]) for r in rows]) for k in ['spots', 'fluorescence']}
    ok = np.ones(len(rows), bool)
    w = np.array([r['well'] for r in rows])
    for well in sorted(set(w)):
        ix = w == well
        if any((len(set(y[ix])) < 2 for y in labels.values())):
            ok[ix] = False
    support.append(dict(cohort=tag, wells=len(set(w)), eligible=len(set(w[ok])), total=len(w), common_cells=sum(ok), both=sum(labels['spots'] * labels['fluorescence']), count_only=sum(labels['spots'] * (1 - labels['fluorescence'])), intensity_only=sum((1 - labels['spots']) * labels['fluorescence']), neither=sum((1 - labels['spots']) * (1 - labels['fluorescence']))))
    for endpoint, y in labels.items():
        for model in cfg['models']:
            prefix = endpoint + '_' + model + '_'
            scores = {k[len(prefix):]: np.array([float(r[k]) for r in rows]) for k in rows[0] if k.startswith(prefix)}
            s, d = aggregate(rows, y, scores, dict(cohort=tag, endpoint=endpoint, model=model), {}, 6, mask=ok)
            summary += s
            details += d
save('common_endpoint_estimates', summary)
save('common_endpoint_wells', details)
save('endpoint_overlap', support)
