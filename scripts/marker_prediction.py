from pathlib import Path
import argparse
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
commands={
    'marker':['paired_comparison'],
    'matched':['marker_endpoints'],
    'statistics':['area_reference','marker_endpoints','corruption_comparison','mask_comparison'],
    'fit-morphology':['feature_ablation','area_dependence','area_reference'],
    'fit-transfer':['cell_line_transfer'],
}
parser=argparse.ArgumentParser()
parser.add_argument('analysis',choices=commands)
args=parser.parse_args()
for name in commands[args.analysis]:
    subprocess.run([sys.executable,'-B',str(root/'src'/(name+'.py'))],check=True,cwd=root)

