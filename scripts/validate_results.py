from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from PIL import Image
from sklearn.metrics import roc_auc_score,average_precision_score
from evaluation import missing_marker

assert Path(missing_marker.__file__).resolve().is_relative_to(root)
cells,_,_=flatten(load())
old=key(read(out,'nuclear_area_predictions'),'cell')
test=[r for r in cells if r['role']=='test']
assert len(old)==len(test)
for r in test:
    assert all(str(r[k])==old[r['cell']][k] for k in ['area','count','object','well','high'])
assert {r['object'] for r in cells if 'bright' in r}==set(key(read(out,'matched_cells'),'object'))
print('Aligned test and matched cells',len(test),len(read(out,'matched_cells')))
tab=out/'tables'
for name,file in [('marker_prediction','marker_comparisons'),('gamma_reconstruction','image_comparisons'),('nf_reconstruction','image_comparisons'),('corruption','corruption_pairs'),('segmentation','mask_pairs'),('line_transfer','transfer_estimates'),('spot_counts','count_estimates'),('matched_endpoints','common_endpoint_estimates')]:
    rows=[r for r in read(tab,name) if r['source']==file]
    originals=read(out,file)
    if file=='image_comparisons':
        originals=[r for r in originals if r['assay']==rows[0]['assay'] and not r['method'].startswith('fluorescence_')]
    assert len(rows)==len(originals)
    for r,t in zip(originals,rows):
        for k in ['metric','reference','method','split','condition','subset','draws','endpoint','cohort','band','contrast']:
            if k in r:assert r[k]==t[k],(name,k,r[k],t[k])
        for k in ['estimate','low','high','adjusted_low','adjusted_high']:
            assert r[k]==t['difference'+('' if k=='estimate' else '_'+k)],(file,k)
scores=read(out,'image_scores')
cut=float(next(r['threshold'] for r in read(tab,'endpoints') if r['endpoint']=='GAMMA'))
for r in scores:
    if r['assay']=='GAMMA':
        assert max(float(r[m]) for m in ['unet','foreground','nuclear'])<cut
for t in read(out,'image_estimates'):
    if t['metric'] not in ['AUROC','AP'] or t['subset']!='endpoint':continue
    metric=roc_auc_score if t['metric']=='AUROC' else average_precision_score
    wells=defaultdict(list)
    for r in scores:
        if (r['assay'],r['split'])==(t['assay'],t['split']):wells[r['well']].append(r)
    ok=[v for v in wells.values() if len(set(r['state'] for r in v))==2]
    assert len(ok)==int(t['wells']) and sum(map(len,ok))==int(t['cells'])
    values=[metric([int(r['state']) for r in v],[float(r[t['method']]) for r in v]) for v in ok]
    assert abs(np.mean(values)-float(t['estimate']))<1e-12,t
for r in read(tab,'direct_fluorescence'):
    original=next(q for q in read(out,r['source']) if all(r[k]==q[k] for k in ['assay','method','split','metric','subset']))
    field='difference' if r['reference'] else 'value'
    assert r[field]==original['estimate']
    for k in ['low','high','adjusted_low','adjusted_high']:
        assert r[field+'_'+k]==original[k]
for r in read(out,'corruption_agreement'):
    assert abs(float(r['original'])-float(r['recovered']))<1e-12
config=json.loads((root/'configs/figures.json').read_text(encoding='utf8'))
for name,meta in config['figures'].items():
    stem=root/'figures'/name
    pdf=stem.with_suffix('.pdf').read_bytes()
    assert b'/FontFile2' in pdf and b'/Subtype /Type3' not in pdf
    with Image.open(stem.with_suffix('.png')) as im:
        assert all(abs(d-config['dpi'])<.1 for d in im.info['dpi'])
        assert all(abs(d-config['dpi']*inch)<=1 for d,inch in zip(im.size,meta['dimensions_inches']))
        im.verify()
    for path in meta['inputs']:
        assert ((E/path[9:]) if path.startswith('external/') else (out/path)).is_file(),path
print('Verified figure pairs, tables and paired rows',len(config['figures']),len(list(tab.glob('*.csv'))),len(read(tab,'paired_statistics')))


