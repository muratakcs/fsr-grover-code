"""Check the classical references in qfsr.ciphers against vectors produced by
third-party reference implementations (tests/external/gen_vectors.py)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qfsr.ciphers import keystream

def main():
    tv = json.load(open(os.path.join(os.path.dirname(__file__), "testvectors.json")))
    for name, cases in tv.items():
        for c in cases:
            z = keystream(name, c["key"], c["iv"], len(c["z"]))
            assert z == c["z"], (name, c.get("source"))
        print(f"{name:14s}: {len(cases)} external vectors OK")

if __name__ == "__main__":
    main()
