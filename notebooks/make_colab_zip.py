"""Pack the emotion package and the data files into colab_upload.zip for the notebook.

Example: python notebooks/make_colab_zip.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [*sorted((ROOT / "emotion").glob("*.py")), ROOT / "data/train.txt", ROOT / "data/test.txt"]

output = ROOT / "colab_upload.zip"
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in FILES:
        archive.write(path, path.relative_to(ROOT).as_posix())
print(f"Wrote {output.name}: {len(FILES)} files, {output.stat().st_size / 1e6:.1f} MB")
