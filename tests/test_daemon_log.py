"""The background service's log is a plain file, so every line has to say when it was written."""
from __future__ import annotations

import re
import subprocess
import sys

RUN_MAIN_UNTIL_ONE_LINE_IS_LOGGED = """
import sys
from companion import daemon

def log_and_stop(_path):
    daemon.logger.info("a line")
    raise KeyboardInterrupt

daemon.wait_for_config = log_and_stop
daemon.main(sys.argv[1])
"""


def test_a_log_line_carries_its_time(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", RUN_MAIN_UNTIL_ONE_LINE_IS_LOGGED, str(tmp_path / "session_registry.db")],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\S* INFO:companion\.daemon:a line$", done.stderr, re.M), done.stderr
