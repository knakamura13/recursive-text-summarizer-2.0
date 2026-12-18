"""The suite never reaches the real user data directory (and its database)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from platformdirs import user_data_dir

from summarizer_web.config import APP_NAME, resolve_data_dir


def test_the_suite_never_uses_the_real_data_directory(tmp_path: Path) -> None:
    real = Path(user_data_dir(APP_NAME, appauthor=False)).resolve()
    used = resolve_data_dir()
    assert used != real and real not in used.parents
    # Collection imported summarizer_web.main, which opens the database at
    # import time: it did so in the session's temporary folder.
    conftest = Path(__file__).with_name("conftest.py")
    (module,) = [m for m in list(sys.modules.values()) if getattr(m, "__file__", None) == str(conftest)]
    session = Path(module.SESSION_DATA_DIR)
    assert session.resolve() != real and (session / "app.db").is_file()
    child = subprocess.run(
        [sys.executable, "-c", "from summarizer_web.config import resolve_data_dir; print(resolve_data_dir())"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(child.stdout.strip()) == used
