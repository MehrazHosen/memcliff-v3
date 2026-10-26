"""Download a model listed in configs/models.json and check that it is complete.

Usage (from the repo root):
    python3 -m memcliff.get_model qwen3-1.7b-q8_0

Uses curl (resumes if the download stops halfway), then checks the size and
the sha256 checksum. The checksum is saved next to the model so later steps
do not need to read the whole file again.
"""

import hashlib
import json
import os
import subprocess
import sys

MODELS_JSON = os.path.join("configs", "models.json")


def sha256_of(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def main(argv):
    with open(MODELS_JSON) as f:
        models = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    if len(argv) != 1 or argv[0] not in models:
        print("usage: python3 -m memcliff.get_model <name>\nnames: %s" % ", ".join(models))
        return 2
    m = models[argv[0]]
    os.makedirs("models", exist_ok=True)
    path = os.path.join("models", m["file"])

    if os.path.exists(path) and os.path.getsize(path) == m["bytes"]:
        print("Already downloaded: %s" % path)
    else:
        print("Downloading %s (%.2f GB) ..." % (m["file"], m["bytes"] / 1e9))
        rc = subprocess.call(["curl", "-L", "--fail", "-C", "-", "-o", path, m["url"]])
        if rc != 0:
            print("Download failed (curl exit code %d). Run the same command again to resume." % rc)
            return 1

    size = os.path.getsize(path)
    if size != m["bytes"]:
        print("Size is wrong: got %d bytes, expected %d. Delete the file and download again." % (size, m["bytes"]))
        return 1

    print("Checking sha256 (takes a minute) ...")
    digest = sha256_of(path)
    with open(path + ".sha256", "w") as f:
        f.write(digest + "  " + m["file"] + "\n")
    if digest != m["sha256"]:
        print("Checksum does not match.\n  got:      %s\n  expected: %s\n"
              "Delete the file and download again. If it still fails, tell Claude." % (digest, m["sha256"]))
        return 1
    print("OK: %s is complete and verified." % path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
