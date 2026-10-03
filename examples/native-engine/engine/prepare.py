# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Identity preparation for the CPU-only native-engine plumbing example."""

import os
import shutil
from pathlib import Path

shutil.copyfile(os.environ["ENGINE_MODEL"], Path(os.environ["ENGINE_DERIVED"]) / "weights.bin")
