"""Download only the three prespecified processed pilot NWBs and pinned behavior.

No raw ecephys/behavior-only substitutions. Existing files are verified, not
overwritten. DANDI metadata and SHA256 are saved for offline reproducibility.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "34ed82a7f34137da3d8e97347140a4f9ef4353d7"
CANDIDATES = [("Lalo", "20230228"), ("Offenbach", "20230109"), ("Offenbach", "20221220")]


def main():
    out = ROOT / "data/reference/multisession"
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / "data/dandi_manifest.csv")
    selected = pd.concat([manifest[manifest.path == f"sub-{s}/sub-{s}_ses-{d}.nwb"]
                          for s, d in CANDIDATES])
    if len(selected) != 3:
        raise ValueError("Prespecified processed candidates not uniquely in local manifest")
    selected.to_csv(out / "candidate_assets.csv", index=False)
    (out / "SELECTION.md").write_text(
        "# Prespecified pilot candidates\n\nChosen from the existing manifest by processed plain NWB name, "
        "small size and distinct recording dates, before inspecting neural effects. No raw `_ecephys` "
        "or behavior-only substitutions. Lalo 20230228 (59.2 MB), Offenbach 20230109 (60.8 MB), "
        "Offenbach 20221220 (70.7 MB).\n\nRequire spike sorting, both aligned arrays, subject identity, "
        "exact source behavior agreement, unique count fingerprints, simultaneous event starts and "
        "original trial correspondence. Apply 90% column coverage and complete cases across all bins "
        "of both epochs; use 98% columns on the SAME trials as a sensitivity if nonempty. Preserve "
        "all failures. The Lalo 20230223 95% subset stays blocked.\n\n" +
        "\n".join(f"curl -fL '{r.download_url}' -o data/raw/{Path(r.path).name}"
                  for r in selected.itertuples()) + "\n")

    def fetch_asset(row):
        response = requests.get(f"https://api.dandiarchive.org/api/assets/{row.asset_id}/", timeout=60)
        response.raise_for_status()
        metadata = response.json()
        (out / f"{row.asset_id}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if metadata["path"] != row.path or metadata["contentSize"] != row.size_bytes:
            raise ValueError("Remote asset differs from the proposed manifest")
        if "spike sorting technique" not in str(metadata["measurementTechnique"]):
            raise ValueError("No spike sorting metadata")
        path = ROOT / "data/raw" / Path(row.path).name
        if not path.exists():
            temp = path.with_suffix(".part")
            with requests.get(row.download_url, timeout=(30, 180), stream=True) as stream:
                stream.raise_for_status()
                with temp.open("wb") as target:
                    for chunk in stream.iter_content(1024 * 1024):
                        target.write(chunk)
            if temp.stat().st_size != row.size_bytes:
                raise ValueError("Download size mismatch")
            if hashlib.sha256(temp.read_bytes()).hexdigest() != metadata["digest"]["dandi:sha2-256"]:
                raise ValueError("DANDI SHA256 mismatch")
            temp.rename(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["digest"]["dandi:sha2-256"]:
            raise ValueError("Existing NWB SHA256 mismatch")
        print(f"Verified {path.name}: {path.stat().st_size:,} bytes", flush=True)
        return {"path": str(path.relative_to(ROOT)), "sha256": digest, "asset_id": row.asset_id}

    with ThreadPoolExecutor(max_workers=3) as pool:
        assets = list(pool.map(fetch_asset, list(selected.itertuples())))
    files = []
    for _, date in CANDIDATES:
        relative = f"data/social_O_L/{date}/results/moog_events/trial_info.csv"
        url = f"https://raw.githubusercontent.com/jazlab/RC_SR_NV_SBY_MJ_2025/{COMMIT}/{relative}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        files.append({"path": relative, "url": url, "sha256": hashlib.sha256(response.content).hexdigest()})
    (out / "manifest.json").write_text(json.dumps({"commit": COMMIT, "files": files, "assets": assets}, indent=2) + "\n")


if __name__ == "__main__":
    main()
