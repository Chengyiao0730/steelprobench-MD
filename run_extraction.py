#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Top-level convenience launcher for the V2 steel extraction pipeline.

Allows users to run directly from the repository root:
    python run_extraction.py --input-dir data/sample_papers --output-dir output/db
"""

from v2.run_extraction import main

if __name__ == "__main__":
    main()
