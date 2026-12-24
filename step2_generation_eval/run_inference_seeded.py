#!/usr/bin/env python3
"""Seeded wrapper for existing MuseGAN inference script."""

import os
import random
import sys

import numpy as np


def main() -> None:
    seed = int(os.environ.get("MUSEGAN_SEED", "1234"))
    np.random.seed(seed)
    random.seed(seed)

    # Ensure project modules are importable.
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    src_root = os.path.join(project_root, "src")
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    from src import inference as inference_module

    # Preserve CLI compatibility with src/inference.py.
    sys.argv[0] = "inference.py"
    inference_module.main()


if __name__ == "__main__":
    main()
