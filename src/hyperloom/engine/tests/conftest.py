# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Do not let a test campaign's exported operator pins leak into another test."""

import os
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def isolated_campaign_environment():
    with patch.dict(os.environ):
        yield
