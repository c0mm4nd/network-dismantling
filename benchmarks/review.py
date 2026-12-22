"""Pinned NetworkX graphs from the Artime et al. review bundled in this repository."""

import hashlib
import lzma
import pickle
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "datasets" / "review"
HASHES = {
    "inf-USAir97": "5acc2df67513495a45cd0bdf6ff7eae953fda9174b161d0aa5cbd24a89883ca6",
    "opsahl-powergrid": "ecf86cc679a4d48e7c3d94f44249665d12eacea4cce55952a5161742e62c0e2f",
    "foodweb-baydry": "5bf26fc195d621785ceecdaf132339ce9e1ad717046f881d9dcc0e072e3277a8",
    "foodweb-baywet": "26150f09fec7d78494cffad4533ee9e20a84887034143883d603b3dda2628a2e",
    "maayan-foodweb": "95018cd54fd5a2457f97e7e343a372cc8df0fc71b609ce70164800943b489783",
    "econ-wm1": "0c3b68821f1028ce49b02dbbf1d5bb9ec524bc8c9385086d3bd66c95e02c2645",
    "dimacs10-celegansneural": "dc973eb5242ac489e290cc3feccb45a53bee17ddd0b95bc7daf38c90bb6b26d2",
    "arenas-meta": "6923bd5773bfd722d0d1cae40e3a51640f5c5033da4a0038c347a9ae8e313150",
    "london_transport_multiplex_aggr": "ed25085fa0bbb21e697fecc3015b10f781ece24f375468b3065760fca34acbd5",
    "librec-filmtrust-trust": "c63287098f646aea4ffa707636b6db0a9a352b14735c43bac061ecd7e9b9e834",
    "maayan-figeys": "12568b2e749a493d3f0804119846b9889a0acd4d987a56701481ab530c8bf792",
    "maayan-vidal": "560dcbdb03c92d2a0aa3fc668e33c4362b35615b03c5250501a69948297c912c",
    "maayan-Stelzl": "afe30c5cdadd00bdf89826fe82dca1f1adbc70396b7a6a4b1b04ecfcaf47fcae",
    "moreno_propro": "d15a812630e27d4085099bd00d96fe906c80361174ced20e5670abd8bafe7be7",
    "dimacs10-polblogs": "346d33bce937f7a04860ec29cd5696a6460dede1877acc6d629bfb5186267330",
    "opsahl-ucsocial": "eb03b4ec4e491317a7e8ea8c5bc7b5d25c169869a017f40714164c76333dd656",
}


def graph(name):
    # Only deserialize the known, versioned inputs.
    expected = HASHES[name]
    payload = (ROOT / f"{name}.pkl.xz").read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Dataset checksum mismatch for {name}")
    return pickle.loads(lzma.decompress(payload))
