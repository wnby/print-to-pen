"""Retrieve only the pinned Idefics3 weights and processor via standard HTTPS."""
import json
from pathlib import Path

import fetch


NAME = "smolvlm"
CONFIG = json.loads(Path(__file__).with_name("smol_inputs.json").read_bytes())[NAME]


def verified(root):
    folder = root / NAME
    for name, record in CONFIG["files"].items():
        if not fetch.valid(folder/name, record):
            raise ValueError(f"Missing or invalid {name}, run smol_fetch.py")
    return folder


if __name__ == "__main__":
    fetch.LOCK = {NAME: CONFIG}
    fetch.main()
