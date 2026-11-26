"""
tests/conftest.py

Shared pytest configuration and fixtures.
"""

import sys
from unittest.mock import MagicMock

# Provide stub modules for heavy dependencies so that tests can import the
# detection package without requiring GPU drivers, model downloads, or
# full torch/ultralytics installations.

# Only stub if not already installed (so real installs are not masked)
for mod in ("ultralytics", "easyocr"):
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()
