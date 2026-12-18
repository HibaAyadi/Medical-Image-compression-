#!/usr/bin/env python
"""Download the MCT-LTDiag dataset (Harvard Dataverse, doi:10.7910/DVN/S3RW15) with resume support.

  nohup python scripts/download_mct_ldiag.py --dest "/path/to/mct_ldiag dataset" > download_mct.log 2>&1 &

Default destination: data/mct_ldiag/ (see config.py). Files with the right size are skipped, so the script can be
re-run after any interruption. Dataverse blocks the default Python User-Agent, hence the explicit header.
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import subprocess
import urllib.request

from common.cases import dataset_root

DOI = "doi:10.7910/DVN/S3RW15"
BASE = "https://dataverse.harvard.edu"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(dataset_root("mct_ldiag")))
    ap.add_argument("--retries", type=int, default=5)
    a = ap.parse_args(argv)

    os.makedirs(a.dest, exist_ok=True)
    url = f"{BASE}/api/datasets/:persistentId/versions/:latest-published/files?persistentId={DOI}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
    files = json.load(urllib.request.urlopen(req))["data"]
    print(f"{len(files)} files, {sum(f['dataFile']['filesize'] for f in files) / 1e9:.2f} GB", flush=True)

    failed = []
    for i, f in enumerate(files, 1):
        d = f["dataFile"]
        out_dir = os.path.join(a.dest, f.get("directoryLabel", ""))
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, d["filename"])
        if os.path.exists(out) and os.path.getsize(out) == d["filesize"]:
            print(f"[{i}/{len(files)}] skip {d['filename']}", flush=True)
            continue
        print(f"[{i}/{len(files)}] get {d['filename']}", flush=True)
        for _ in range(a.retries):
            subprocess.run(["wget", "-q", "-c", "-O", out, f"{BASE}/api/access/datafile/{d['id']}?format=original"])
            if os.path.exists(out) and os.path.getsize(out) == d["filesize"]:
                break
        else:
            failed.append(d["filename"])
            print(f"FAILED {d['filename']}", flush=True)
    print("DONE. failed:", failed, flush=True)


if __name__ == "__main__":
    main()
