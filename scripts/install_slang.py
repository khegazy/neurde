# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Download the Slang shader compiler into ``.tools/slang``.

The script picks the release asset of ``VERSION`` for the operating system and the CPU
architecture. It unpacks the asset and marks ``slangc`` and ``slangd`` executable on
Unix. It does nothing when ``slangc`` is already there.

``make shaders`` in ``docs/`` uses the compiler that the script installs when ``slangc``
is not on the ``PATH``, and the docs workflow runs the script before it. The script uses
only the standard library and no neurde module. Nothing imports it.
"""

import platform
import stat
import urllib.request
import zipfile
from pathlib import Path

VERSION = "2026.11"  # Update this to pin your team to a specific compiler version


def get_platform_info() -> tuple[str, str]:
    """
    Name the operating system and the CPU architecture of the machine.

    Returns:
        The operating system (``macos``, ``windows`` or ``linux``) and the architecture
        (``x86_64`` or ``aarch64``), as the Slang release assets spell them.

    Raises:
        ValueError: If the architecture is neither x86-64 nor ARM64.
    """
    system = platform.system().lower()
    machine = platform.machine().lower()

    # Map OS
    if system == "darwin":
        os_name = "macos"
    elif system == "windows":
        os_name = "windows"
    else:
        os_name = "linux"

    # Map Architecture
    if machine in ["x86_64", "amd64"]:
        arch = "x86_64"
    elif machine in ["arm64", "aarch64"]:
        arch = "aarch64"
    else:
        raise ValueError(f"Unsupported architecture: {machine}")

    return os_name, arch


def main() -> None:
    """Download and unpack the Slang release unless it is already installed."""
    root_dir = Path(__file__).parent.parent
    tools_dir = root_dir / ".tools"
    slang_dir = tools_dir / "slang"

    if (slang_dir / "bin" / "slangc").exists() or (
        slang_dir / "bin" / "slangc.exe"
    ).exists():
        print("Slang is already installed.")
        return

    os_name, arch = get_platform_info()
    asset_name = f"slang-{VERSION}-{os_name}-{arch}.zip"
    url = f"https://github.com/shader-slang/slang/releases/download/v{VERSION}/{asset_name}"

    print(f"Downloading Slang compiler from: {url}")

    tools_dir.mkdir(exist_ok=True)
    zip_path = tools_dir / asset_name

    # Download
    urllib.request.urlretrieve(url, zip_path)

    # Extract
    print(f"Extracting to {slang_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(slang_dir)

    # Cleanup zip
    zip_path.unlink()

    # Ensure executable permissions on Unix systems
    if os_name != "windows":
        for exe in ["slangc", "slangd"]:
            exe_path = slang_dir / "bin" / exe
            if exe_path.exists():
                exe_path.chmod(exe_path.stat().st_mode | stat.S_IEXEC)

    print("Slang installation complete!")


if __name__ == "__main__":
    main()
