#!/usr/bin/env python3
"""Inventory DANDI:001435 without downloading ~804 GiB of raw NWB data.

Example: python scripts/01_dandi_inventory.py --output data/dandi_manifest.csv
Requires internet access to api.dandiarchive.org.
"""
import argparse
from pathlib import Path
import requests
import pandas as pd

BASE = 'https://api.dandiarchive.org/api/dandisets/001435/versions/draft/assets/'


def inventory(url=BASE):
    rows = []
    page = url
    while page:
        r = requests.get(page, timeout=45)
        r.raise_for_status()
        obj = r.json()
        for a in obj['results']:
            asset_id = a.get('asset_id', a.get('identifier'))
            rows.append({
                'path': a.get('path'),
                'asset_id': asset_id,
                'size_bytes': a.get('size'),
                'size_GiB': round(a.get('size', 0) / 2**30, 3),
                'download_url': f'https://api.dandiarchive.org/api/assets/{asset_id}/download/'
                if asset_id else '',
            })
        page = obj.get('next')
    return pd.DataFrame(rows).sort_values('size_bytes')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='data/dandi_manifest.csv')
    p.add_argument('--limit-gib', type=float, default=5.0,
                   help='Only propose downloads at most this big')
    args = p.parse_args()
    df = inventory()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'Inventory saved: {len(df)} assets, total {df.size_bytes.sum()/2**30:.2f} GiB')
    print(df[['size_GiB', 'path']].head(20).to_string(index=False))
    candidates = df[df.size_GiB <= args.limit_gib]
    if len(candidates):
        print('\nSmallest asset within cap:')
        print(candidates.iloc[0][['path', 'size_GiB']].to_string())
        print('\nDownload one selected file using:')
        print(f'dandi download --output-dir data/raw "{candidates.iloc[0].download_url}"')
    else:
        print(f'\nNo assets <= {args.limit_gib} GiB. DO NOT download whole archive.')
        print('Inspect the manifest and consider cloud range-streaming of an NWB file.')


if __name__ == '__main__':
    main()
