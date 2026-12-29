from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from functools import lru_cache
import string
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.titlesize':8.6,'axes.titleweight':'bold','axes.labelsize':7.6,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65,'axes.edgecolor':'#53636d','text.color':'#192e3c','xtick.labelsize':7,'ytick.labelsize':7,'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.fontsize':6.8,'legend.frameon':False,'pdf.fonttype':42,'savefig.dpi':600,'figure.dpi':110,'lines.linewidth':1.2,'axes.titlepad':7})
blue,orange,green,purple,gray,red,navy='#1966a0','#cd620e','#00856c','#8355a0','#637681','#bd405c','#173954'
palette=[orange,blue,green,purple,gray,red,navy]
figdir=root/'figures';figdir.mkdir(exist_ok=True)
manifest={};used=set();examples=[]
@lru_cache(None)
def source(file):return read(out,file)
def select(file,**kw):
    used.add(file+'.csv')
    return [r for r in source(file) if all(r.get(k)==str(v) for k,v in kw.items())]
def one(file,**kw):
    a=select(file,**kw)
    if len(a)!=1:raise ValueError((file,kw,len(a)))
    return a[0]
def vec(a,k):return np.array([float(r[k]) for r in a])
def color(k):
    k=k.lower().replace('u-net','unet')
    if k in ['nuclear','consistency']:return red
    if 'area' in k and not 'without' in k:return orange
    if 'copy' in k or 'nearest' in k or 'structur' in k:return green
    if 'unet' in k or 'original' in k:return purple
    if 'boost' in k:return '#008ca4'
    if 'forest' in k or 'rf' in k:return blue
    if 'rgme' in k or 'mmsl' in k:return '#aa5079'
    return gray
def canvas(h,ratios,cols=2):
    global fig,grid,letters
    used.clear()
    fig=plt.figure(figsize=(7.55,h),layout='constrained')
    fig.get_layout_engine().set(w_pad=.08,h_pad=.08,wspace=.04,hspace=.035)
    grid=fig.add_gridspec(len(ratios),cols,height_ratios=ratios)
    letters=iter(string.ascii_lowercase)
def panel(i,j,title):
    ax=fig.add_subplot(grid[i,j])
    ax.set_title('('+next(letters)+')  '+title,loc='left')
    return ax
def finish(name,cohort,note):
    for ax in fig.axes:
        if isinstance(ax.xaxis.get_major_locator(),mpl.ticker.AutoLocator):
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
    fig.supxlabel(note,fontsize=7,color=navy)
    fig.canvas.draw()
    for ch,ax in zip(string.ascii_lowercase,sorted(fig.axes,key=lambda x:x.get_subplotspec().num1)):
        title=ax.get_title(loc='left')
        if title:ax.set_title('('+ch+')'+title[3:],loc='left')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        box=ax.get_tightbbox(renderer)
        if box.x0<0 or box.y0<0 or box.x1>fig.bbox.x1+1 or box.y1>fig.bbox.y1+1:print('Bounds',name,ax.get_title(loc='left'))
    manifest[name]=dict(inputs=sorted(used),cohort=cohort,legend=note,dimensions_inches=list(fig.get_size_inches()))
    for suffix in ['pdf','png']:fig.savefig(figdir/(name+'.'+suffix),dpi=600)
    plt.close(fig)
    print(name,flush=True)
def points(ax,labels,sets,delta=False,limits=None,desc=False):
    for j,(label,rows,keyname) in enumerate(sets):
        assert len(rows)==len(labels)
        for i,(name,r) in enumerate(zip(labels,rows)):
            if not r.get(keyname):continue
            val=float(r[keyname]);y=i+(j-(len(sets)-1)/2)*.31
            col=color(name);prefix='value_' if keyname=='value' else ''
            if delta and r.get('adjusted_low') and not desc:
                l,h=float(r['adjusted_low']),float(r['adjusted_high'])
                ax.plot([l,h],[y,y],color=col,lw=.8,alpha=.85)
            if r.get(prefix+'low'):
                l,h=float(r[prefix+'low']),float(r[prefix+'high'])
                ax.plot([l,h],[y,y],color=col,lw=2.3,solid_capstyle='butt')
            ax.plot(val,y,marker=['o','D','s'][j],ms=4.2,mec=col,mfc='white' if j==1 else col,mew=.95,clip_on=False)
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.45,-.55)
    if delta:ax.axvline(0,color='#89949b',lw=.8,ls='--',zorder=-1)
    if delta and max(abs(x) for x in ax.get_xlim())<1e-5:ax.set_xlim(-.01,.01)
    if limits:ax.set_xlim(*limits)
    elif not delta:ax.set_xlim(0,1)
    ax.set_xlabel('   '.join([['●','◇','■'][j]+' '+label for j,(label,_,_) in enumerate(sets)]))
def dual(ax,labels,fun,field='estimate',delta=False,desc=False):
    points(ax,labels,[(m,[fun(k,m) for k in labels.values()],field) for m in ['AUROC','AP']],delta,desc=desc)
def scatter(ax,x,y,xl,yl,ref=False,col=blue):
    ax.scatter(x,y,s=16 if len(x)<50 else 4,alpha=.9 if len(x)<50 else .28,c=col,lw=0,rasterized=True)
    if ref:
        hi=max(max(x),max(y))*1.035
        ax.plot([0,hi],[0,hi],ls='--',c=gray,lw=.8);ax.set(xlim=(0,hi),ylim=(0,hi))
    ax.set(xlabel=xl,ylabel=yl)
def heat(ax,z,labels,columns,lo=0,hi=1,fmt='.2f'):
    z=np.array(z,float);ax.imshow(z,cmap='viridis',vmin=lo,vmax=hi,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(columns)),columns);ax.set_yticks(range(len(labels)),labels)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,format(v,fmt) if np.isfinite(v) else '–',ha='center',va='center',fontsize=6.5,color='white' if v<lo+(hi-lo)*.49 else '#11232f')
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(length=0)
splits={'Ordinary':'test','Held line':'ood_test'}
ci='Thick lines: 95% intervals. Thin extensions: family-adjusted intervals for paired differences.'
features=dict(zip(['Area','Geometry','Intensity','Texture','Structural','Area + geometry','Area + intensity','Area + texture','Area + structural','No explicit area','No direct size','Area + residuals','Complete'],cfg['features']))
learners=['forest','boosting','logistic']
def morph(k,m='AP',model='forest',ep='spots',band='all'):
    return one('morphology_estimates',model=model,configuration=k,endpoint=ep,band=band,metric=m)
def morphology():
    canvas(8.35,[1,1,1.3])
    cells=select('count_predictions')
    ax=panel(0,0,'Nuclear area by measured state')
    for j,(name,col) in enumerate([('Low',blue),('High',orange)]):
        a=vec([r for r in cells if int(r['high'])==j],'area')
        ax.ecdf(a,label=f'{name} (n = {len(a):,})',color=col)
    ax.set(xscale='log',xlabel='Nuclear area (stored units)',ylabel='Cumulative fraction');ax.legend()
    ax=panel(0,1,'Within-well area–count association')
    r=select('within_well_associations',x='area',y='count')
    scopes=['all','MDA231','MDA468','controls']
    points(ax,['All','MDA-MB-231','MDA-MB-468','Controls'],[(m,[next(b for b in r if b['scope']==s and b['statistic']==m) for s in scopes],'estimate') for m in ['Pearson','Spearman']],limits=(-1,1))
    ids={'Area':'area_score','RF':'random_forest11','Boosting':'gradient_boosting11','Count-tail':'count_tail11'}
    dual(panel(1,0,'Spot-state discrimination'),ids,lambda k,m:one('marker_estimates',method=k,metric=m))
    dual(panel(1,1,'Difference from recovered area'),dict(list(ids.items())[1:]),lambda k,m:one('marker_comparisons',method=k,metric=m,reference='area_score',draws=cfg['original_draws']),delta=True)
    for j,model in enumerate(learners[:2]):
        labels={k:v for k,v in features.items() if v.startswith('area_') or v in ['complete','without_area','without_size']}
        points(panel(2,j,['RF','Boosting'][j]+' · ΔAP vs area'),labels,[('ΔAP',[morph(k,model=model) for k in labels.values()],'estimate')],True)
    finish('morphological_evidence','Test cells for area distributions. All eligible wells for associations. Test group macro for discrimination.',ci)
    canvas(7.7,[1,1])
    for i,ep in enumerate(['spots','density']):
        for j,m in enumerate(['AUROC','AP']):
            heat(panel(i,j,('Absolute count' if i==0 else 'Spot density')+' · '+m),[[float(morph(k,m,l,ep)['value']) for l in learners] for k in features.values()],features,['RF','Boosting','Logistic'])
    finish('feature_ablation','Original test groups; endpoint-specific eligibility.','Group-macro discrimination   •   Density cutoff: training 95th percentile   •   No direct size retains possible size proxies')
    canvas(6,[1,1])
    for j,model in enumerate(learners[:2]):
        dual(panel(0,j,['RF','Boosting'][j]+' · density gain over area'),{k:v for k,v in features.items() if v in ['without_area','without_size','complete','area_residual']},lambda k,m:morph(k,m,model,'density'),delta=True)
        a=panel(1,j,['RF','Boosting'][j]+' · count state by area')
        points(a,['Area','Area + residuals','Complete'],[(label,[morph(k,'AP',model,'spots',band) for k in ['area','area_residual','complete']],'value') for label,band in [('Lower AP','lower'),('Upper AP','upper')]])
    finish('conditional_area','Training-median split; group macro mixed wells within each band.','Lower band: one eligible group, points only. Upper: 95% intervals. Density: thin extensions show adjusted limits.')
def quantitative():
    canvas(8,[1,1,1])
    r=select('count_predictions');y=vec(r,'count')
    scatter(panel(0,0,'Measured count and area'),vec(r,'area'),y,'Nuclear area (stored units)','Measured spots')
    for i,(name,k) in enumerate([('Area exposure','offset'),('Exposure + no direct size','offset_without_size'),('Exposure + complete','offset_complete')],1):
        scatter(panel(i//2,i%2,name),y,vec(r,k),'Measured spots','Predicted spots',True,[gray,orange,green,blue][i])
    names=['Area exposure','Area covariate','Offset + area','No direct size','Area + residuals','Complete']
    ks=['offset','covariate_area','offset_area','offset_without_size','offset_area_residual','offset_complete']
    a=[one('count_estimates',model=k,reference='offset_area' if k=='offset' else 'offset',metric='MAE') for k in ks]
    points(panel(2,0,'Spot-count error'),names,[('Group-macro MAE',a,'value')],limits=(0,max(vec(a,'value_high'))*1.1))
    points(panel(2,1,'Difference from exposure alone'),names[1:],[('ΔMAE',a[1:],'estimate')],True)
    finish('quantitative_marker_prediction','Original test, all cells and wells. Same observations in all three identity plots.',ci)

def matched():
    canvas(9.1,[1,1,1.1,1.1])
    r=select('matched_cells');assert len(set(i['object'] for i in r))==len(r)
    for i,(l,k,n,m) in enumerate([('count','intensity','Spot count','Nuclear fluorescence'),('area','count','Nuclear area','Spot count'),('area','intensity','Nuclear area','Nuclear fluorescence')]):
        scatter(panel(i//2,i%2,'Matched cells · '+m.lower()),vec(r,l),vec(r,k),n,m,col=blue if i==0 else orange)
    ax=panel(1,1,'Marker prevalence · eligible cells')
    rows=[one('matched_'+s+'_estimates',configuration='area',model='forest',metric='AP',endpoint=e) for s in splits.values() for e in ['spots','fluorescence']]
    for j,b in enumerate(rows):
        v=float(b['prevalence']);ax.barh(j,v,color=[blue,purple][j%2],height=.62)
        ax.text(v+.01,j,b['cells']+' eligible',va='center',fontsize=7)
    ax.set(yticks=range(4),yticklabels=['Test · count','Test · intensity','Held · count','Held · intensity'],xlabel='Positive fraction of all test cells',xlim=(0,.48));ax.invert_yaxis()
    for j,(label,s) in enumerate(splits.items()):
        keys={'Count · area':('spots','area'),'Count · RF':('spots','complete'),'Intensity · area':('fluorescence','area'),'Intensity · RF':('fluorescence','complete')}
        dual(panel(2,j,label+' · shared eligible wells'),keys,lambda k,m:one('common_endpoint_estimates',cohort='matched_'+s,model='forest',endpoint=k[0],configuration=k[1],metric=m),'value')
        dual(panel(3,j,label+' · gain over own area'),{'Count · RF':('spots','forest'),'Count · boosting':('spots','boosting'),'Intensity · RF':('fluorescence','forest'),'Intensity · boosting':('fluorescence','boosting')},lambda k,m:one('common_endpoint_estimates',cohort='matched_'+s,model=k[1],endpoint=k[0],configuration='complete',metric=m),delta=True)
    finish('matched_marker_endpoints','All matches in scatter; endpoint-specific eligibility in prevalence; common group macro below.',ci)
def transfer():
    canvas(8.7,[1,1,1])
    ids={'Area':'area','Logistic':'logistic_11','RF':'random_forest_11','Boosting':'gradient_boosting_11','Count-tail':'count_tail_11','Regression':'marker_regression_11','MMSL':'MMSL_11'}
    for j,(line,title) in enumerate([('MDA231','231 → 468'),('MDA468','468 → 231')]):
        for i,(ep,t) in enumerate([('spots','historical cutoff'),('source_cut','source cutoff'),('spots','historical Δ vs area')]):
            dual(panel(i,j,title+' · '+t),ids if i<2 else dict(list(ids.items())[1:]),lambda k,m:one('transfer_estimates',source=line,endpoint=ep,configuration=k,metric=m),'value' if i<2 else 'estimate',i==2)
    finish('cell_line_transfer','Source-only fits. Full channels. Target test group macro.','Cell line and acquisition plate coincide. Thick: 95% intervals. Thin: adjusted limits for paired differences.')
    canvas(8.8,[1,1])
    for i,line in enumerate(['MDA231','MDA468']):
        for j,ep in enumerate(['spots','source_cut']):
            a=select('transfer_estimates',source=line,endpoint=ep,metric='AP')
            rows=[r['configuration'] for r in a]
            labels=[k.replace('random_forest','RF').replace('gradient_boosting','Boosting').replace('marker_regression','Regression').replace('_',' ') for k in rows]
            heat(panel(i,j,line+' source · '+['historical','source cutoff'][j]),[[float(one('transfer_estimates',source=line,endpoint=ep,configuration=k,metric=m)['value']) for m in ['AUROC','AP']] for k in rows],labels,['AUROC','AP'])
    finish('transfer_channels','Separate directions and thresholds.','10: DAPI only     01: structural only     11: both channels     •     Group-macro discrimination')
    canvas(9.7,[1,1,1])
    keys={a:b for a,b in features.items() if not b.startswith('area_') and b!='without_area' or b=='area_residual'}
    for j,(line,target) in enumerate([('MDA231','MDA468'),('MDA468','MDA231')]):
        for i,ep in enumerate(['spots','source_cut']):
            f=line+'_to_'+target+'_estimates'
            cols=[(m,v) for m in learners for v in ['AUROC','AP']]
            values=[[float(one(f,configuration=k,endpoint=ep,model=m,metric=v)['value']) for m,v in cols] for k in keys.values()]
            heat(panel(i,j,line+' · '+['historical','source cutoff'][i]),values,keys,['RF A','RF P','GB A','GB P','LR A','LR P'])
        dual(panel(2,j,line+' · source cutoff Δ vs area'),dict(list(ids.items())[1:]),lambda k,m:one('transfer_estimates',source=line,endpoint='source_cut',configuration=k,metric=m),delta=True)
    finish('transfer_features','Line labels denote source. Top and middle raw features. Bottom masked pipeline, both channels.','A: AUROC   P: AP   GB: boosting   LR: logistic   •   Bottom: masked models, thick 95% and thin adjusted intervals')
def channels():
    canvas(7.4,[1,1,1])
    ids=['random_forest','gradient_boosting','count_tail','MMSL','marker_regression','masked_MLP']
    for j,metric in enumerate(['AUROC','AP']):
        heat(panel(0,j,'Missing channels · '+metric),[[float(one('tables/channel_ablation',method=k,metric=metric,mask=m)['value']) for m in ['10','01','11']] for k in ids],['RF','Boosting','Count-tail','MMSL','Regression','Masked MLP'],['DAPI','Structural','Both'])
        a=select('tables/component_ablation',mask='11',metric=metric)
        points(panel(1,j,'Full MMSL − ablation · '+metric),[r['ablation'].replace('_',' ') for r in a],[(metric,a,'full_minus_ablation')],True)
    for j,metric in enumerate(['brier','ap']):
        a=[r for r in select('tables/calibration',metric=metric) if r['comparison'].split(' minus ')[0].split('+')[0]==r['comparison'].split(' minus ')[-1]]
        points(panel(2,j,'Platt − uncalibrated · '+metric.upper()),[r['protocol'].replace('LOPO_to_MDA','To ').replace('WITHIN_PLATE_WELLS','Within')+' / '+r['seed'] for r in a],[(metric.upper(),a,'delta')],True)
    finish('channel_and_calibration','Top and center: test group macro. Bottom: separate well-macro calibration protocols by seed.','Original 95% paired intervals. Calibration uses separate within-plate and held-plate protocols.')

def img(k,m,assay,s,d=False,sub='endpoint'):
    return one('image_comparisons' if d else 'image_estimates',assay=assay,split=s,subset=sub,method=k,metric=m)
def montage(assay):
    ax=panel(0,slice(None),('NF-κB' if assay=='NF' else 'γH2AX')+'  ·  paired crops, common linear scale 0–1')
    meta=json.loads((E/(assay+'_cells.json')).read_text())
    raw=np.load(E/(assay+'_images.npz'));original=raw['images']
    hist=np.load(E/(assay+'_RECONSTRUCTIONS.npz'));lookup={meta[i]['id']:j for j,i in enumerate(hist['indices'])}
    used.update(['external/'+assay+'_'+f for f in ['cells.json','images.npz','RECONSTRUCTIONS.npz']])
    if assay=='GAMMA':
        new=np.load(out/'loss_reconstructions.npz');local={k:i for i,k in enumerate(new['ids'])}
        used.add('loss_reconstructions.npz')
    labels=['DAPI','DHE','Measured','Copy','Nearest','U-Net','DHE U-Net'] if assay=='NF' else ['DAPI','Cy5','Measured','Copy','Nearest','U-Net','FG loss','Nuclear loss']
    tiles=[];rows=[]
    for j,(label,s) in enumerate(splits.items()):
        for state in [0,1]:
            a=sorted(select('spatial_errors',assay=assay,split=s,method='unet',state=state),key=lambda r:(float(r['foreground_mae']),r['id']))
            frac=.25 if state==j else .75
            r=a[round(frac*(len(a)-1))];k=r['id'];p=lookup[k];i=hist['indices'][p]
            assert meta[i]['role']==s and raw['state'][i]==state and np.array_equal(hist['original'][p],original[i])
            assert np.array_equal(hist['copy_structural'][p],original[i,2])
            row=[*original[i,[0,2,1]],*[hist[m][p] for m in ['copy_structural','nearest_structural','unet']]]
            if assay=='NF':row.append(hist['unet_structural'][p])
            else:
                h=local[k];assert new['indices'][h]==i
                row.extend([new[m][h] for m in ['foreground','nuclear']])
            rows.append(('Test' if j==0 else 'Held')+' · '+['low','high'][state]+'\nMAE Q'+str(int(frac*4)))
            tiles.append(row);examples.append(dict(assay=assay,id=k,role=s,state=state,quantile=frac,mae=r['foreground_mae']))
    mosaic(ax,tiles,rows,labels)
def mosaic(ax,tiles,rows,labels):
    width=tiles[0][0].shape[0];stride=width+2
    z=np.ones((len(rows)*stride-2,len(labels)*stride-2))
    for j,tile in enumerate(tiles):
        for i,v in enumerate(tile):z[j*stride:j*stride+width,i*stride:i*stride+width]=v
    ax.imshow(z,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    ax.set_xticks(np.arange(len(labels))*stride+(width-1)/2,labels)
    ax.set_yticks(np.arange(len(rows))*stride+(width-1)/2,rows)
    ax.tick_params(length=0,top=True,labeltop=True,bottom=False,labelbottom=False,pad=3)
    for sp in ax.spines.values():sp.set_visible(False)
def structural():
    canvas(10.65,[2.55,1.35,1.15,1.05,1])
    montage('NF')
    labels={'Copy':'copy_structural','Nearest':'nearest_structural','U-Net':'unet','DHE U-Net':'unet_structural'}
    for j,(label,s) in enumerate(splits.items()):
        a=select('image_scores',assay='NF',split=s)
        ax=panel(1,j,label+' · marker scores')
        scatter(ax,vec(a,'copy_structural'),vec(a,'unet'),'DHE log ratio','U-Net log ratio',col=green)
        r=one('image_associations',assay='NF',split=s,well='pooled',left='unet',right='copy_structural')
        ax.text(.04,.91,'Spearman ρ = '+format(float(r['spearman']),'.3f'),transform=ax.transAxes)
        points(panel(2,j,label+' · spatial fidelity'),labels,[(t,[img(k,m,'NF',s) for k in labels.values()],'estimate') for m,t in [('foreground_mae','FG MAE'),('ssim','SSIM')]])
        dual(panel(3,j,label+' · marker state'),dict(labels,Morphology='morphology'),lambda k,m:img(k,m,'NF',s))
        a=[]
        for m in ['foreground_mae','ssim','AUROC','AP']:
            r=img('copy_structural',m,'NF',s,True)
            a.append(dict(estimate=-float(r['estimate']),low=-float(r['high']),high=-float(r['low'])))
        points(panel(4,j,label+' · U-Net − copy'),['FG MAE','SSIM','AUROC','AP'],[('Difference',a,'estimate')],True,(-.17,.26),True)
    finish('structural_information','NF, test and held line. All cells for scores, mixed wells for ranking.','Three recorded groups only   •   Descriptive resampling ranges   •   Q1 and Q3 refer to original foreground MAE')
def gamma():
    canvas(10.65,[2.45,1.6,1.1,1.5,1.2])
    montage('GAMMA')
    labels={'Original':'unet','FG loss':'foreground','Nuclear':'nuclear'}
    cut=float(one('tables/endpoints',endpoint='GAMMA')['threshold'])
    for j,(label,s) in enumerate(splits.items()):
        r=select('image_scores',assay='GAMMA',split=s)
        ax=panel(1,j,label+' · nuclear intensity')
        for name,k in labels.items():ax.scatter(vec(r,'measured'),vec(r,k),s=5,alpha=.45,color=color(name),label=name,lw=0,rasterized=True)
        ax.set(xlabel='Measured mean',ylabel='Predicted mean',ylim=(-.004,cut*1.16))
        ax.axhline(cut,ls='--',lw=.8,color=gray);ax.axvline(cut,ls='--',lw=.8,color=gray)
        ax.legend(ncol=3,loc='center',bbox_to_anchor=(.5,.65),columnspacing=.6,handletextpad=.1,markerscale=2)
        ax=panel(2,j,label+' · intensity distribution')
        for name,k in dict(labels,Measured='measured').items():ax.ecdf(vec(r,k),c=navy if k=='measured' else color(name))
        ax.set(xlabel='Nuclear mean (linear near zero)',ylabel='Cumulative fraction')
        ax.set_xscale('symlog',linthresh=.005);ax.axvline(cut,ls='--',lw=.8,color=gray)
        ax.set_xticks([0,.01,.05,.2,.5],['0','.01','.05','.2','.5'])
        dual(panel(3,j,label+' · ranking'),{'Zero':'zero','Copy':'copy_structural','Nearest':'nearest_structural','DAPI U-Net':'unet_dapi','Cy5 U-Net':'unet_structural',**labels},lambda k,m:img(k,m,'GAMMA',s))
        dual(panel(4,j,label+' · change from original'),{'FG loss':'foreground','Nuclear':'nuclear'},lambda k,m:img(k,m,'GAMMA',s,True),delta=True)
    finish('fluorescence_reconstruction','Gamma test and held line. Original and controlled seed means. Symlog linear to .005.','Navy: measured. Dashed: marker threshold. Thick: 95% intervals. Thin: adjusted limits. Q1/Q3: foreground MAE.')
def prediction():
    canvas(9.7,[1]*4)
    ids={'Original':'unet','Nuclear':'nuclear','Area':'fluorescence_logistic_area','RF':'fluorescence_forest_complete','Boosting':'fluorescence_boosting_complete'}
    for j,(label,s) in enumerate(splits.items()):
        for i,sub in enumerate(['endpoint','common']):
            r=img('unet','AUROC','GAMMA',s,sub=sub)
            dual(panel(i*2,j,label+' · '+['fluorescence','common'][i]+' (n = '+r['cells']+')'),ids,lambda k,m:img(k,m,'GAMMA',s,sub=sub))
            dual(panel(i*2+1,j,label+' · Δ vs original U-Net'),dict(list(ids.items())[1:]),lambda k,m:img(k,m,'GAMMA',s,True,sub),delta=True)
    finish('fluorescence_prediction','Matched fluorescence labels, well macro. Common requires both endpoints mixed.','n = eligible cells   •   Common: mixed wells for both endpoints   •   Thick: 95% intervals   •   Thin: adjusted limits')
def diagnostics():
    canvas(10,[1,1,1,1])
    a=select('constant_loss_profile',role='train')
    ax=panel(0,0,'Training loss for constant images')
    for k,l,col in [('original','Original',purple),('foreground','Foreground',gray),('nuclear','Nuclear MAE',red)]:
        ax.plot(vec(a,'constant'),vec(a,k),'o-',ms=3,color=col,label=l)
    ax.legend();ax.set(xlabel='Constant intensity',ylabel='Loss component')
    ax=panel(0,1,'Training pixel intensities')
    z=np.load(E/'GAMMA_images.npz')
    used.update(['external/GAMMA_images.npz','external/GAMMA_cells.json'])
    tr=np.array([r['role']=='train' for r in json.loads((E/'GAMMA_cells.json').read_text())])
    for mask,col,name in [('cells',gray,'Cell'),('nuclei',purple,'Nucleus')]:
        v=z['images'][tr,1].astype(float)[z[mask][tr]]
        counts,edges=np.histogram(v,bins=128,range=(0,1))
        ax.stairs(1-counts.cumsum()/len(v),edges,baseline=None,label=name,color=col)
    ax.legend();ax.set(xlabel='Intensity',ylabel='Fraction above intensity',ylim=(0,1))
    for j,(label,s) in enumerate(splits.items()):
        ax=panel(1,j,label+' · checkpoint ranking')
        names=[];values=[]
        for k,l in [('reconstruction','Original'),('foreground','FG loss'),('nuclear','Nuclear')]:
            for seed in [200,201]:
                r=one('seed_discrimination',assay='GAMMA',kind=k,split=s,seed=seed)
                names.append(l+' '+str(seed));values.append([float(r['AUROC']),float(r['AP']),float(r['mean'])])
            m='unet' if k=='reconstruction' else k
            names.append(l+' mean');values.append([float(img(m,v,'GAMMA',s)['estimate']) for v in ['AUROC','AP']]+[float(one('image_ranges',assay='GAMMA',split=s,variable=m)['mean'])])
        heat(ax,values,names,['AUROC','AP','Mean signal'],fmt='.3g')
        ax=panel(2,j,label+' · nuclear profiles')
        a=select('nuclear_spatial_profiles',split=s)
        names=['Measured','Original','Copy','Nearest','FG loss','Nuclear']
        for k,metric in enumerate(['mean_spatial_sd','mean_nuclear_p99','mean_fraction_above_01']):
            ax.barh(np.arange(len(a))+.23*(k-1),vec(a,metric),height=.22,color=[blue,purple,orange][k],label=['SD','P99','Fraction > 0.1'][k])
        ax.set_yticks(range(len(a)),names);ax.invert_yaxis();ax.set_xlim(0,.32);ax.legend(loc='lower right',handlelength=1,fontsize=6)
        ax=panel(3,j,label+' · original U-Net by well')
        a=select('spatial_errors',assay='GAMMA',split=s,method='unet')
        b=[r for r in select('fluorescence_wells',split=s) if np.isfinite(float(r['AUROC']))]
        scatter(ax,[np.mean([float(r['foreground_mae']) for r in a if r['well']==t['well']]) for t in b],vec(b,'AUROC'),'Foreground MAE','Marker AUROC',col=purple)
        ax.set_ylim(-.04,1.04);ax.axhline(.5,ls='--',lw=.7,c=gray)
    finish('reconstruction_diagnostics','Gamma train and evaluation wells; arithmetic seed means. SD and P99 within nuclei.','Mean signal: nuclear readout. Exact zeros retained. Ranking can vary even at negligible intensity.')

allnames={'RF':'RF','RF + aug':'RF_aug','Boosting':'boosting','Boost + aug':'boosting_aug','Uniform':'uniform','Uniform + aug':'uniform_aug','Attention':'attention','Attention + aug':'attention_aug','Quality':'quality','RGME − stability':'RGME_no_stability','RGME':'RGME','Fixed area':'fixed_area','Fixed shape':'fixed_geometry','Fixed RF':'fixed_forest','Fixed boosting':'fixed_boosting','Crop area':'segmented_area','Crop shape':'segmented_geometry','Crop RF':'segmented_forest','Crop boosting':'segmented_boosting'}
def corruptrow(s,k,c,m='ap'):
    return one('corruption_summary',method=k,split=s,condition=c,metric=m)
def robustness():
    canvas(10.5,[1,1,1,1.1])
    ids={a:b for a,b in allnames.items() if b in ['RF','RF_aug','boosting_aug','attention','RGME_no_stability','RGME','fixed_forest','fixed_boosting','segmented_forest','segmented_boosting']}
    for j,(label,s) in enumerate(splits.items()):
        points(panel(0,j,label+' · average precision'),ids,[(title,[corruptrow(s,k,cond) for k in ids.values()],'value') for title,cond in [('Clean','clean'),('Corrupted','corrupted')]])
        for i,ref in enumerate(['own_clean','RF_aug'],1):
            sub={a:b for a,b in ids.items() if b!=ref}
            points(panel(i,j,label+['',' · change from clean',' · Δ vs augmented RF'][i]),sub,[('ΔAP',[one('corruption_pairs',method=k,split=s,condition='corrupted',metric='ap',reference=ref) for k in sub.values()],'estimate')],True)
        heat(panel(3,j,label+' · AP by family and level'),[[float(corruptrow(s,k,cond)['value']) for cond in ['blur','dropout','saturation','occlusion','boundary','severity_1','severity_2']] for k in ids.values()],ids,['Blur','Drop','Sat.','Occl.','Mask','Mild','Sev.'],0,.8)
    finish('corruption_robustness','Well macro AP; seeds then conditions within wells. Fixed and crop refer to original and resegmented masks.','Thick: 95% intervals. Thin: adjusted limits. Drop: dropout. Sat.: saturation. Occl.: occlusion. Mask: dilation.')
    canvas(9.4,[1,1])
    cols=['clean']+[f'{k}_{i}' for k in ['blur','dropout','saturation','occlusion','boundary'] for i in [1,2]]
    for i,(label,s) in enumerate(splits.items()):
        heat(panel(i,slice(None),label+' · average precision'),[[float(corruptrow(s,k,cond)['value']) for cond in cols] for k in allnames.values()],allnames,['Clean']+[k+' '+str(j) for k in ['Blur','Drop','Sat.','Occl.','Mask'] for j in [1,2]],0,.8)
    finish('corruption_conditions','All methods and individual conditions.','1: mild     2: severe     •     Fixed: original mask     Crop: recalculated mask     •     Both panels use the same scale')
def segmentation():
    from corrupted_features import corrupt,ndi
    from skimage.filters import threshold_otsu
    z=np.load(E/'GAMMA_images.npz');x=z['images'].astype('f');n=z['nuclei'];c=z['cytoplasm']
    meta=json.loads((E/'GAMMA_cells.json').read_text())
    canvas(10,[1.35,1.65,1.1,1])
    used.update(['external/GAMMA_cells.json','external/GAMMA_images.npz','crop_scores.csv','crop_measurements.json'])
    seed=json.loads((out/'crop_measurements.json').read_text())['historical']['seeds'][0]
    which=np.random.default_rng(seed).integers(0,2,len(meta))
    with (out/'crop_scores.csv').open() as stream:
        index={(r['id'],r['condition']):r for r in csv.DictReader(stream) if int(r['seed'])==seed and r['method']=='segmented_area'}
    tiles=[];rowlabels=[]
    for label,s in splits.items():
        valid=[i for i,r in enumerate(meta) if r['role']==s and which[i]==0 and all(index[r['id'],k]['measured']==flag for k,flag in [('clean','True'),('blur_2','True'),('dropout_2','False'),('occlusion_2','False')])]
        i=min(valid,key=lambda i:meta[i]['id'])
        examples.append(dict(assay='GAMMA',role=s,id=meta[i]['id'],seed=seed,channel='DAPI'))
        for cond in ['blur','dropout','occlusion']:
            a=corrupt(x[i:i+1],n[i:i+1],c[i:i+1],cond,2,which[i:i+1])[0][0,0]
            m=ndi.gaussian_filter(a,1);lab,_=ndi.label(m>threshold_otsu(m));p=lab[32,32]
            mask=lab==p if p else np.zeros_like(n[i])
            assert (mask.sum()>=30)==(index[meta[i]['id'],cond+'_2']['measured']=='True')
            tiles.append([x[i,0],a,n[i],mask])
            rowlabels.append(('Test' if s=='test' else 'Held')+' · '+cond)
    ax=panel(0,slice(None),'Severe DAPI corruption · registered crop masks')
    mosaic(ax,[a+b for a,b in zip(tiles[:3],tiles[3:])],['Blur','Dropout','Occlusion'],['Test DAPI','Corrupt','Original','Recalc.','Held DAPI','Corrupt','Original','Recalc.'])
    for j,(label,s) in enumerate(splits.items()):
        a=select('crop_coverage',split=s,mode='segmented')
        cond=list(dict.fromkeys(r['condition'] for r in a))
        lab=['Clean','Blur 1','Blur 2','Dropout 1','Dropout 2','Saturation 1','Saturation 2','Occlusion 1','Occlusion 2','Dilation 1','Dilation 2']
        heat(panel(1,j,label+' · segmentation'),[[np.mean([float(r[k]) for r in a if r['condition']==v]) for k in ['coverage','mean_dice']] for v in cond],lab,['Coverage','Dice'],0,1,fmt='.3f')
        methods=['area','geometry','forest','boosting'];labels=['Area','Geometry','RF','Boosting']
        points(panel(2,j,label+' · corrupted AP'),labels,[(t,[corruptrow(s,m+'_'+k,'corrupted') for k in methods],'value') for t,m in [('Fixed','fixed'),('Recalculated','segmented')]])
        points(panel(3,j,label+' · recalculated − fixed'),labels,[('ΔAP',[one('mask_pairs',method=k,metric='ap',condition='corrupted',split=s) for k in methods],'estimate')],True)
    finish('segmentation_robustness','First lexical eligible DAPI ID per split with blur success and both severe failures. Training imputation retained.','Crop segmentation with imputation   •   1: mild, 2: severe   •   Thick: 95% intervals. Thin: adjusted limits.')
def mechanisms():
    canvas(6,[1,1])
    for j,(label,s) in enumerate(splits.items()):
        for i,(field,title) in enumerate([('degraded_weight','gate response'),('rank','probability change')]):
            ax=panel(i,j,label+' · '+title)
            rows=[r for r in select('tables/gate_measurements',split=s) if r[field]]
            methods=['attention','attention_aug','quality','RGME_no_stability','RGME']
            for y,k in enumerate(methods):
                a=[r for r in rows if r['method']==k]
                for h,v in enumerate(['clean_weight','degraded_weight'] if not i else ['highest','lowest']):
                    b=vec(a,v) if not i else vec([r for r in a if r['rank']==v],'mean_absolute_probability_change')
                    if len(b):
                        ax.plot(np.mean(b),y+.24*(h-.5),marker=['o','D'][h],color=[blue,orange][h],ms=4)
            ax.set_yticks(range(5),['Attention','Attention + aug','Quality','RGME − stability','RGME']);ax.invert_yaxis()
            ax.set_xlabel('● Untouched    ◆ Degraded' if i==0 else '● Highest weight    ◆ Lowest weight')
            ax.set_xlim(0,1 if not i else .12)
    finish('channel_weighting','Mean stored diagnostics across seeds, excluding shared boundary distortions from channel-specific gate comparisons.','Top: mean channel weight. Bottom: mean absolute probability change after blurring the indicated channel.')
def wells():
    canvas(6.6,[1,1])
    for j,(label,s) in enumerate(splits.items()):
        ax=panel(0,j,label+' · marker scores')
        for k,name,col in [('measured','Measured',navy),('unet','U-Net',purple),('copy_structural','Copy',green)]:
            ax.ecdf(vec(select('image_scores',split=s,assay='NF'),k),label=name,color=col)
        ax.legend(loc='lower right');ax.set(xlabel='NF-κB log ratio',ylabel='Cumulative fraction')
        ax=panel(1,j,label+' · within-well AUROC')
        a=select('image_scores',split=s,assay='GAMMA')
        from common import metrics
        values=[]
        for w in sorted(set(r['well'] for r in a)):
            rows=[r for r in a if r['well']==w]
            if len(set(r['state'] for r in rows))<2:continue
            values.append([w.split(':')[-1]]+[metrics(vec(rows,'state'),vec(rows,k))[0] for k in ['unet','nuclear','copy_structural']])
        for i,col in enumerate([purple,red,green]):ax.scatter([v[i+1] for v in values],np.arange(len(values))+.18*(i-1),s=10,color=col)
        ax.set_yticks(range(len(values)),[v[0] for v in values]);ax.axvline(.5,ls='--',color=gray,lw=.7)
        ax.set(xlim=(-.03,1.03),xlabel='γH2AX AUROC')
    finish('well_discrimination','All NF test scores and eligible mixed gamma wells.','Bottom: purple = original U-Net, red = nuclear consistency, green = structural copy.')

