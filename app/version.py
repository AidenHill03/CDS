"""app/version.py -- single source of truth for the app's own identity:
product name, version, and author. Read by the window title, the About
dialog, and (via the PyInstaller spec) the packaged .app's own metadata --
one place to bump for a release, not three.
"""

PRODUCT_NAME = "Project Phoenix"
VERSION = "1.0.0-rc.2"
AUTHOR = "Aiden Hill"


def bundle_version(version: str = VERSION) -> str:
    """The numeric part of `version` ("1.0.0-rc.1" -> "1.0.0"): macOS's
    CFBundleShortVersionString/CFBundleVersion and Windows' file version
    take only dot-separated integers."""
    return version.split("-", 1)[0].split("+", 1)[0]
