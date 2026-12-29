from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scientific_plots import *

if __name__=='__main__':
    for draw in [morphology, quantitative, matched, transfer, channels, structural,
                 gamma, diagnostics, prediction, robustness, segmentation, mechanisms, wells]:
        draw()
    config=dict(figures=manifest, examples=examples, font='DejaVu Sans', palette=palette,
        dpi=600,pdf_fonttype=42,scale='Shared linear 0 to 1 for image panels. Exact zeros retained.',
        selection='MAE ordered within split and state, ID tie break. Ordinary low and held high Q1, others Q3. First archived corruption seed, lexical first DAPI ID with clean and blur success and dropout and occlusion failure.',
        metrics=dict(AUROC='ROC area',AP='Average precision',MAE='Mean absolute error',SSIM='Structural similarity'),
        statistics='See analysis.json and microscopy.json for families. Outer limits where shown are Bonferroni adjusted. NF ranges descriptive only. Endpoints in results/tables/endpoints.csv.',
        sources='Paths relative to results. external/ denotes images asset directory. Tables retain source stems.')
    (root/'configs/figures.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf8')
