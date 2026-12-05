"""Regenerate the released dPCA component presentation in a new output directory."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from project_neuro.dpca_presentation import generate,ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/presentation_final/dpca')
    args=parser.parse_args()
    generate(args.output)


if __name__=='__main__':
    main()
