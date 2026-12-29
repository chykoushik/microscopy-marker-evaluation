from pathlib import Path
import argparse
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
commands={
    'reconstruction':['fluorescence_diagnostics','reconstruction','spatial_validation'],
    'checkpoints':['reconstruction_seeds'],
    'corruption':['corruption_comparison','mask_comparison'],
    'fit-losses':['reconstruction_loss'],
    'fit-crops':['corruption_robustness'],
}
parser=argparse.ArgumentParser()
parser.add_argument('analysis',choices=commands)
args=parser.parse_args()
for name in commands[args.analysis]:
    subprocess.run([sys.executable,'-B',str(root/'src'/(name+'.py'))],check=True,cwd=root)

