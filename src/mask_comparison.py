from fluorescence_diagnostics import *
data=read(out,'crop_wells')
res=[]
for split in ['test','ood_test']:
    for metric in ['ap','auroc']:
        series=defaultdict(list)
        for r in data:
            if r['role']!=split or not np.isfinite(float(r[metric])):continue
            for condition in [r['condition']]+(['corrupted'] if r['condition']!='clean' else []):
                series[condition,r['method'],r['well']].append(float(r[metric]))
        for cond in sorted(set(k[0] for k in series)):
            ws=sorted(set(k[2] for k in series if k[0]==cond))
            for method in ['area','geometry','forest','boosting']:
                diff=[np.mean(series[cond,'segmented_'+method,w])-np.mean(series[cond,'fixed_'+method,w]) for w in ws]
                res.append(dict(split=split,metric=metric,condition=cond,method=method,contrast='segmented minus fixed',wells=len(ws),**interval(diff,ws,8,macro=False)))
save('mask_pairs',res)

