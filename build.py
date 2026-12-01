"""Build the installable .okscript archive for this plugin.

Run from any directory:
    python build.py
"""

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN_ID = "nte-fish-event"
MANIFEST = ROOT / "manifest.json"
OUTPUT = ROOT / "dist" / f"{PLUGIN_ID}.okscript"
BASE_FILES = [
    "manifest.json",
    "fish_event_task.py",
    "fish_vision.py",
    "fish_event_profile.json",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
]


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("file_name") != PLUGIN_ID:
        raise SystemExit("manifest.file_name must match PLUGIN_ID")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BASE_FILES:
            source = ROOT / name
            if not source.is_file():
                raise SystemExit(f"missing required file: {name}")
            archive.write(source, f"{PLUGIN_ID}/{name}")
    print(f"built: {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
