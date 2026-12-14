"""Run the pinned benchmark using the runtime's current Python module name."""

import runpy
import sys

# MetaX linked providers must initialize Torch before the native extension.
# Native-first loading reproduces a libc double free at process shutdown.
import torch
from infinilm import _core

sys.modules["infinicore"] = _core
runpy.run_path("examples/bench.py", run_name="__main__")
