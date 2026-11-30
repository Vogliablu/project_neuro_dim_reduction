# Prespecified pilot candidates

Chosen from the existing manifest by processed plain NWB name, small size and distinct recording dates, before inspecting neural effects. No raw `_ecephys` or behavior-only substitutions. Lalo 20230228 (59.2 MB), Offenbach 20230109 (60.8 MB), Offenbach 20221220 (70.7 MB).

Require spike sorting, both aligned arrays, subject identity, exact source behavior agreement, unique count fingerprints, simultaneous event starts and original trial correspondence. Apply 90% column coverage and complete cases across all bins of both epochs; use 98% columns on the SAME trials as a sensitivity if nonempty. Preserve all failures. The Lalo 20230223 95% subset stays blocked.

curl -fL 'https://api.dandiarchive.org/api/assets/99cf406e-0fae-4a04-950e-1e706305557b/download/' -o data/raw/sub-Lalo_ses-20230228.nwb
curl -fL 'https://api.dandiarchive.org/api/assets/70d015e7-3124-4799-90eb-0d0450d0bfb5/download/' -o data/raw/sub-Offenbach_ses-20230109.nwb
curl -fL 'https://api.dandiarchive.org/api/assets/a3c0abac-0cf2-47e2-9781-50b79d60f503/download/' -o data/raw/sub-Offenbach_ses-20221220.nwb
