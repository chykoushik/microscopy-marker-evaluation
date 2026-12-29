from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
tab=out/'tables'
tab.mkdir(exist_ok=True)
R=asset(json.loads((root/'configs/microscopy.json').read_text(encoding='utf-8-sig'))['corruption'])
G=asset(cfg['calibration'])
splits=[dict(assay='spots',split=r['role'],cells=r['cells'],wells=r['wells'],groups=r['groups'],positive=r['marker_high']) for r in read(M,'DATASET_COUNTS') if r['dataset']=='TNBC']
arch=json.loads((E/'CONFIG.json').read_text())
defs=[]
for r in arch['assays']:
    assay=r['assay']
    defs.append(dict(endpoint=assay,measurement='log nuclear to cytoplasmic ratio' if assay=='NF' else 'normalized nuclear mean',operator='>',threshold=r['state_cutoff'],definition='training control 95th percentile'))
    meta=json.loads((E/(assay+'_cells.json')).read_text())
    for s in r['role_cells']:
        a=[i for i in meta if i['role']==s]
        splits.append(dict(assay=assay,split=s,cells=len(a),wells=len(set(i['well_id'] for i in a)),groups=len(set(i['group'] for i in a)),positive=sum(int(i['state']) for i in a)))
for line,cut in sorted(set((r['context'],r['cutoff']) for r in read(M,'SPLIT_MANIFEST') if r['dataset']=='TNBC')):
    defs.append(dict(endpoint='spots',measurement='Cy3 spot count',operator='>',threshold=cut,definition=line))
defs.append(dict(endpoint='density',measurement='spots per stored area unit',operator='>',threshold=json.loads((out/'density_threshold.json').read_text())['value'],definition='training 95th percentile'))
save('tables/cohorts',splits);save('tables/endpoints',defs)
tables=defaultdict(list)
def add(table,src,rows,estimand='',**extra):
    for r in rows:
        a=dict(r)
        if 'source' in a:a['source_line']=a.pop('source')
        if '_to_' in src:a['source_line'],a['target']=a['cohort'].split('_to_')
        if a.get('cohort')=='matched_ood_test':a['split']='ood_test'
        if src=='mask_pairs':
            b=denom[a['split']]
            assert b['wells']==a['wells']
            a.update({k:b[k] for k in ['groups','cells','positive']})
        if src in ['SUMMARY','ABLATION_COMPARISONS']:a['split']='test'
        if 'configuration' in a:
            a['features' if 'model' in a else 'method']=a.pop('configuration')
        if 'model' in a:a['method']=a.pop('model')
        if 'role' in a:a['split']=a.pop('role')
        if 'eligible_wells' in a:a['wells']=a.pop('eligible_wells')
        if 'estimate' in a:
            delta='reference' in a or 'contrast' in a
            for k in ['estimate','low','high','adjusted_low','adjusted_high']:
                if k in a:
                    dest=('difference' if delta else 'value')+('' if k=='estimate' else '_'+k)
                    a[dest]=a.pop(k)
        a={k:('' if str(v).lower()=='nan' else v) for k,v in a.items()}
        entry=dict(source=src,estimand=estimand,**extra)
        entry.update(a)
        tables[table].append(entry)
        if entry.get('difference') and 'difference_low' in entry:
            tables['paired_statistics'].append(entry)
for name,file in [('marker_prediction','marker_estimates'),('marker_prediction','marker_comparisons'),('feature_contributions','area_reference_estimates'),('spot_counts','count_estimates'),('matched_endpoints','common_endpoint_estimates'),('matched_endpoints','matched_test_estimates'),('matched_endpoints','matched_ood_test_estimates'),('line_transfer','transfer_estimates'),('line_transfer','MDA231_to_MDA468_estimates'),('line_transfer','MDA468_to_MDA231_estimates')]:
    add(name,file,read(out,file),'group macro',split='test',endpoint='absolute count' if name=='spot_counts' else 'spots',subset='common' if file.startswith('common') else 'endpoint',representation='raw descriptors' if '_to_' in file else 'channel PCA and area' if file=='transfer_estimates' else '')
for r in read(out,'morphology_estimates'):
    add('conditional_area' if r['band']!='all' else 'feature_contributions','morphology_estimates',[r],'group macro',split='test')
for file in ['image_estimates','image_comparisons']:
    for r in read(out,file):
        direct=r['method'].startswith('fluorescence_')
        name='nf_reconstruction' if r['assay']=='NF' else 'direct_fluorescence' if direct else 'gamma_reconstruction'
        add(name,file,[r],'well macro',endpoint=r['assay'])
        if name=='gamma_reconstruction' and r['method'] in ['nuclear','foreground','unet'] and r['metric'] in ['AUROC','AP']:
            tables['direct_fluorescence'].append(tables[name][-1])
        if name=='gamma_reconstruction' and r['method'] in ['unet','foreground','nuclear'] and r.get('reference','unet')=='unet':
            tables['reconstruction_objectives'].append(tables[name][-1])
for file in ['reconstruction_estimates','reconstruction_comparisons']:
    for r in read(out,file):
        add('nf_reconstruction' if r['assay']=='NF' else 'gamma_reconstruction',file,[r],'well macro',endpoint=r['assay'],subset='endpoint')
for r in read(out,'seed_discrimination'):
    file=f"{r['assay']}_{r['kind']}_{r['seed']}.pt"
    ck=next((x for x in read(out,'image_checkpoints') if x['file']==file),None)
    if not ck:
        ck=min((x for x in read(out,'loss_validation') if x['method']==r['kind'] and x['seed']==r['seed']),key=lambda x:float(x['validation']))
        file=f"{r['kind']}_loss_{r['seed']}.pt"
    r.update(file=file,selected_epoch=ck['epoch'],validation=ck['validation'],sha256=ck.get('sha256',''))
    b=next(q for q in read(out,'image_estimates') if q['method']=='unet' and q['subset']=='endpoint' and q['metric']=='AUROC' and q['split']==r['split'] and q['assay']==r['assay'])
    add('checkpoint_performance','seed_discrimination',[r],'well macro ranking; cell score distribution',**{k:b[k] for k in ['wells','groups','positive','cells']})
denom={r['split']:r for r in read(out,'corruption_summary')}
for name,file in [('corruption','corruption_summary'),('corruption','corruption_pairs'),('segmentation','mask_pairs'),('segmentation','crop_coverage')]:
    add(name,file,read(out,file),'crop measurement' if file=='crop_coverage' else 'well macro',endpoint='GAMMA')
for name,d,file in [('channel_ablation',M,'SUMMARY'),('component_ablation',M,'ABLATION_COMPARISONS'),('calibration',G,'06_CORRECTION_RESULTS'),('calibration',G,'PAIRED'),('gate_measurements',R,'GATE_WEIGHTS'),('gate_measurements',R,'COUNTERFACTUAL')]:
    a=[r for r in read(d,file) if r.get('dataset','TNBC')=='TNBC' and r.get('context','pooled')=='pooled']
    add(name,file,a,'group macro' if d==M else 'well macro' if d==G else 'channel diagnostics',endpoint='GAMMA' if d==R else 'spots')
for r in read(out,'corruption_summary'):
    if r['method'].startswith(('fixed_','segmented_')):
        add('segmentation','corruption_summary',[r],'well macro',endpoint='GAMMA')
for r in read(out,'count_diagnostics'):
    add('spot_counts','count_diagnostics',[r],'cell distribution',endpoint='absolute count')
for table,k in [('calibration','delta'),('component_ablation','full_minus_ablation')]:
    for r in tables[table]:
        if r.get(k):
            tables['paired_statistics'].append(dict(r,difference=r[k],difference_low=r['low'],difference_high=r['high']))
for name,rows in tables.items():
    save('tables/'+name,rows)
    saved=read(tab,name)
    assert len(saved)==len(rows)
    for r,s in zip(rows,saved):assert all(s[k]==str(v) for k,v in r.items())
print(len(tables)+2,'tables')





