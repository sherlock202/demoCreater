"""Keep the default test run off the local neural model."""

from __future__ import annotations

import os

os.environ["VOCAL_EXTRACTOR_BACKEND"] = "classic"
