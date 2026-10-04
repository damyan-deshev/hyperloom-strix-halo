# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Distribution notices must survive wheel packaging with their exact source bytes."""

import io
import runpy
import zipfile
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
CHECKER = runpy.run_path(str(ROOT / "scripts/check_wheel_contents.py"))
CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text())
NOTICES = [
    path.relative_to(ROOT).as_posix()
    for pattern in CONFIG["project"]["license-files"]
    for path in ROOT.glob(pattern)
    if path.is_file()
]


def _check_wheel(*, missing="", altered="", expression=None, declare=True):
    metadata = "License-Expression: " + (expression or CONFIG["project"]["license"]) + "\n"
    if declare:
        metadata += "".join(f"License-File: {name}\n" for name in NOTICES)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("example-1.dist-info/METADATA", metadata)
        for name in NOTICES:
            if name != missing:
                content = b"changed notice" if name == altered else (ROOT / name).read_bytes()
                archive.writestr("example-1.dist-info/licenses/" + name, content)
    with zipfile.ZipFile(buffer) as archive:
        return CHECKER["_check_license_metadata"](CONFIG, archive, archive.namelist())


def test_complete_distribution_retains_all_declared_notices():
    assert _check_wheel() == []


@pytest.mark.parametrize("notice", ["LICENSE", "LICENSES/Apache-2.0.txt", "THIRD_PARTY.md", "REUSE.toml"])
def test_missing_packaged_notice_fails_even_when_metadata_declares_it(notice):
    assert any(notice in error and "missing" in error for error in _check_wheel(missing=notice))


def test_changed_upstream_copyright_or_license_text_fails():
    assert any("LICENSE" in error and "differs" in error for error in _check_wheel(altered="LICENSE"))


def test_mit_only_metadata_cannot_describe_the_mixed_distribution():
    assert any("License-Expression" in error for error in _check_wheel(expression="MIT"))


def test_undeclared_notice_files_fail_even_when_present():
    assert any("License-File" in error for error in _check_wheel(declare=False))
