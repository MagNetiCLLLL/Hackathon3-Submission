"""Save scan manifests and verify image content for manual pairs."""

import hashlib
import json

import numpy as np


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(raw):
    return hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
