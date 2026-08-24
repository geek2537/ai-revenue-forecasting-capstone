#!/usr/bin/env python
"""Run every unit test suite with one command."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main() -> int:
    suite = unittest.defaultTestLoader.discover(
        os.path.join(ROOT, "unittests"),
        pattern="*Tests.py",
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
