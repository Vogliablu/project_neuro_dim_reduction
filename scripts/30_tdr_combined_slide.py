"""Generate one cohort-summary geometry and paired-recording TDR slide."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from project_neuro.tdr_combined_slide import generate,ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/presentation_final/tdr_static')
    generate(parser.parse_args().output)


if __name__=='__main__':main()
