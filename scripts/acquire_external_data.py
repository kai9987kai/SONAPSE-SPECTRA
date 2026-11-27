"""Opt-in acquisition and SHA-256 verification for external biological and structural datasets.

Core synthetic benchmarks require ZERO network access. This script verifies existing local caches
under data/external/ against pinned cryptographic digests or downloads them on explicit user request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_EXT = ROOT / "data" / "external"
MANIFEST_PATH = DATA_EXT / "provenance_manifest.json"
HEADERS = {"User-Agent": "sonapse-spectra-acquire/0.1.0"}

PINNED_LARVA = {
    "larva-LICENSE.txt": {
        "url": "https://raw.githubusercontent.com/kai9987kai/SYNAPSE-ATLAS/8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d/data/larva-LICENSE.txt",
        "sha256": "eafa6585c8e7a3f99fc62ce108d069ecf422c769a78fb980009505bafd14ddb9",
    },
    "larva-full.json": {
        "url": "https://raw.githubusercontent.com/kai9987kai/SYNAPSE-ATLAS/8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d/data/larva-full.json",
        "sha256": "99757188cd2a85c34e9175ec5de6db66173cc8a147ef5fe1067d38eb02126c3d",
    },
    "README-linked.md": {
        "url": "https://raw.githubusercontent.com/kai9987kai/SYNAPSE-ATLAS/8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d/data/linked-larva/README-linked.md",
        "sha256": "5f5d744379465008374677044e4d1b91ad6ce6809d02a96ae7310a38ac9303a8",
    },
}

PINNED_PDB = {
    "1CRN.pdb": "42199a30a0701864a2a5cc76cd7f35cc544cd0e65fbcf63e03c166543249b811",
    "1UBQ.pdb": "d4a6812d8951cf6594e6a0763f089e35f5a80b62acb3c117b2c5565228a7b161",
    "1L2Y.pdb": "5d1bbb545a312dfff1ae1e64b6d8addecb2f561ddc4011aeb5bee9d1dfcd4438",
    "1VII.pdb": "ebecd3d6c0dd9c8b34bcbea9b57c73e4f73986cc674150f0aaa0687db66e77ef",
    "5PTI.pdb": "5f7c9d165cc405e709c5e5437864356dac55534ecb4cea07f3692f9f23845c20",
    "1SHG.pdb": "1b64db54178d7ca24b2a9c1e375e143ff4a67c5e3ed9bf17b1c0eaee6032eccb",
    "1PGA.pdb": "908f8dbf3bb7567f36eec4683eb8cfab5ac0c011dfee1b9c940cab7f482bc841",
    "1ENH.pdb": "9d4774cb36cefbc2b44cec83a72622d31e5e5a1a8ca0bd8cc1c6be98a5deeb0a",
    "2CI2.pdb": "8a42f06a0a59074eddf9ac6274962057fc965a1256dce268d96b9d903ba4ae4d",
    "1CSP.pdb": "0b3335beb32172e4e8fab1cf6533db795f88de71f46192904aff67a23a6f5b9e",
    "1TEN.pdb": "5b2165e4e495d05e230c6438a8585966578fc70006ec228ac0a0d8b65d06c73c",
    "1A2P.pdb": "f666c1dc491d6994a859f647959c7c8bc9546fdaa4a9be6dfb520955ffbbf903",
}
# Correct 1A2P hash from manifest
PINNED_PDB["1A2P.pdb"] = "f666c1dc491d6994a859f647953c7c8bc9546fdaa4a9be6dfb520955ffbbf903"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_or_fetch(download: bool = False) -> dict:
    larva_dir = DATA_EXT / "larva_drosophila"
    pdb_dir = DATA_EXT / "rcsb_pdb_cc0"
    larva_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    report = {"larva": {}, "pdb": {}, "all_verified": True}

    for fname, spec in PINNED_LARVA.items():
        fpath = larva_dir / fname
        if not fpath.exists() and download:
            req = urllib.request.Request(spec["url"], headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                fpath.write_bytes(resp.read())
        if fpath.exists():
            digest = sha256_file(fpath)
            ok = digest == spec["sha256"]
            report["larva"][fname] = {"present": True, "sha256_ok": ok, "sha256": digest}
            if not ok:
                report["all_verified"] = False
        else:
            report["larva"][fname] = {"present": False, "sha256_ok": False}
            report["all_verified"] = False

    for fname, expected_sha in PINNED_PDB.items():
        fpath = pdb_dir / fname
        if not fpath.exists() and download:
            url = f"https://files.rcsb.org/download/{fname}"
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                fpath.write_bytes(resp.read())
        if fpath.exists():
            digest = sha256_file(fpath)
            ok = digest == expected_sha
            report["pdb"][fname] = {"present": True, "sha256_ok": ok, "sha256": digest}
            if not ok:
                report["all_verified"] = False
        else:
            report["pdb"][fname] = {"present": False, "sha256_ok": False}
            report["all_verified"] = False

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or opt-in fetch cached external datasets.")
    parser.add_argument("--download", action="store_true", help="Download missing files over HTTPS")
    args = parser.parse_args()
    res = verify_or_fetch(download=args.download)
    print(json.dumps(res, indent=2))
    if not res["all_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
