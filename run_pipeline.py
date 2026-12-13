"""Entry point for the complete churn-analytics training workflow."""
import argparse
from src.pipeline import run_training

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Train FT-Transformer + XGBoost stacking churn pipeline')
    parser.add_argument('--input',default=None,help='Optional input CSV path; defaults to IBM Telco sample download')
    parser.add_argument('--target',default='Churn',help='Binary target column (default: Churn)')
    parser.add_argument('--fast',action='store_true',help='Use fewer trees/epochs for a faster smoke run')
    parser.add_argument('--download-data',action='store_true',help='Compatibility flag; default behavior already downloads the IBM CSV')
    args=parser.parse_args()
    run_training(input_path=args.input,target=args.target,fast=args.fast)
