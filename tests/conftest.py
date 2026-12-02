import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def prior_presentation_hashes():
    """Four versioned presentation exports postdate both frozen pilot manifests."""
    folder = "results/tdr/Lalo_20230223/"
    return {
        folder + "geometry_13_presentation.png": "24aecd75bec94abe078b42c5e8bb27a9d3007eac20b9d4d913383f03ed4e5a12",
        folder + "geometry_13_presentation.svg": "67cbb3ac234c32cb0bcb51ff251d0f2f0ab920d4053609f53888f91cc41c572a",
        folder + "geometry_13_presentation_v2.png": "d4f740b211c7f375b6c5962daa7383aa7fc42f9f1e576872657ffa7c7c0574cb",
        folder + "geometry_13_presentation_v2.svg": "58ea95105841c4250b1926846800023d6a6d9928f0f9d4a0a2335c3cd05a5776",
    }
