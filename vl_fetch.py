"""Fetch the pinned Qwen checkpoint and processor. No repository code is executed."""
import json
from pathlib import Path

import fetch


NAME = "qwen2vl"
CONFIG = json.loads(Path(__file__).with_name("vl_inputs.json").read_bytes())[NAME]


def verified(path):
    folder = path / NAME
    for name, data in CONFIG["files"].items():
        if not fetch.valid(folder/name, data):
            raise ValueError(f"Missing or invalid {name}, run vl_fetch.py")
    return folder


if __name__ == "__main__":
    fetch.LOCK = {NAME: CONFIG}
    fetch.main()
