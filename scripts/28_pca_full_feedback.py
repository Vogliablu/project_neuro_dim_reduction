"""Reconstruct −3 to +3 second feedback activity in the released PCA basis."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from project_neuro.pca_full_feedback import generate,ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/presentation_final/pca_full_feedback')
    p.add_argument('--draws',type=int,default=500)
    args=p.parse_args()
    if args.draws<2:p.error('--draws must be at least two')
    generate(args.output,args.draws)


if __name__=='__main__':main()
