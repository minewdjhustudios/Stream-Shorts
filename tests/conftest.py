import os
import sys
import tempfile

_TMP = tempfile.mkdtemp(prefix="shorts_tests_")
os.environ["STREAM_AUTOMATION_BASE"] = _TMP          # tests never touch your real work/logs/config folders
os.environ["STREAM_INTEL_DIR"] = os.path.join(_TMP, "shared")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "config"))

import shutil
shutil.copytree(os.path.join(ROOT, "library"), os.path.join(_TMP, "library"), dirs_exist_ok=True)
