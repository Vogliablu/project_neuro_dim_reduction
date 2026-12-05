"""Regenerate fixed-basis PCA slides. See results/presentation_final/pca/REPORT.md."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from project_neuro.pca_presentation import generate,ROOT,DRAWS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/presentation_final/pca')
    parser.add_argument('--draws',type=int,default=DRAWS)
    parser.add_argument('--tables-only',action='store_true')
    args=parser.parse_args()
    if args.draws<2:
        parser.error('--draws must be at least 2')
    generate(args.output,args.draws,args.tables_only)


if __name__=='__main__':
    main()
