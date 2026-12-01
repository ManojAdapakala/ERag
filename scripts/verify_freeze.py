"""
Verifies that all files listed in research/freeze/freeze_manifest.json
match their recorded SHA-256 digests exactly.
"""
import os
import sys
import json
import hashlib

def verify():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest_path = os.path.join(base_dir, "research", "freeze", "freeze_manifest.json")
    if not os.path.exists(manifest_path):
        print(f"[FAIL] Freeze manifest not found at {manifest_path}")
        sys.exit(1)

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    files = data.get("files", {})
    mismatches = []
    missing = []

    for rel_path, meta in files.items():
        full_path = os.path.join(base_dir, rel_path.replace("/", os.sep))
        if not os.path.exists(full_path):
            missing.append(rel_path)
            continue
        with open(full_path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != meta["sha256"]:
            mismatches.append((rel_path, meta["sha256"], digest))

    if missing or mismatches:
        print(f"[FAIL] Freeze verification failed!")
        for m in missing:
            print(f"  Missing file: {m}")
        for path, exp, act in mismatches:
            print(f"  Hash mismatch in {path}: expected {exp[:8]}... got {act[:8]}...")
        sys.exit(1)

    print(f"[PASS] All {len(files)} frozen files match freeze_manifest.json exactly.")

if __name__ == "__main__":
    verify()

