"""Load the original DarkFlare scripts (in ``models/``) without side effects.

Several original files run model grids, delete hard-coded directories
(``shutil.rmtree``) or redirect ``sys.stdout`` when imported.  This loader
executes only:

* imports (minus packages that are not needed: extinction, tqdm, pandas, seaborn);
* ``from constants import *`` / ``from input_bbhf import *``, resolved to the
  file in the same folder and loaded the same way;
* function definitions;
* top-level assignments to plain names (``x = ...``).

Bare expressions (prints, grid runs), loops, ifs and attribute assignments
(``sys.stdout = ...``) are skipped.
"""

import ast
import contextlib
import io
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGACY_DIR = REPO / "models"

_DROP_MODULES = {"extinction", "tqdm", "pandas", "seaborn"}
_LOCAL_STAR = {"constants", "input_bbhf"}


def _keep(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
        return not any(m.split(".")[0] in _DROP_MODULES for m in mods)
    if isinstance(node, ast.FunctionDef):
        return True
    if isinstance(node, ast.Assign):
        return all(isinstance(t, (ast.Name, ast.Tuple)) for t in node.targets)
    return False


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load(relative_path, namespace=None, quiet=True):
    """Execute the safe subset of ``models/<relative_path>``; return its namespace."""
    path = LEGACY_DIR / relative_path
    ns = {"__name__": f"legacy_{path.stem}", "__file__": str(path)} if namespace is None else namespace
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = io.StringIO()
    silence = contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext()
    with _in_dir(path.parent), silence:
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module in _LOCAL_STAR:
                load(Path(relative_path).parent / f"{node.module}.py", ns, quiet)
                continue
            if not _keep(node):
                continue
            code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
            try:
                exec(code, ns)
            except Exception as exc:          # a module-level assignment that needs a dropped import
                if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
                    raise
                ns.setdefault("__skipped__", []).append((node.lineno, repr(exc)))
    return ns


def call(ns, func, *args, **kwargs):
    """Call a legacy function quietly, from its own folder (relative CSV paths)."""
    folder = Path(ns["__file__"]).parent
    with _in_dir(folder), contextlib.redirect_stdout(io.StringIO()):
        return ns[func](*args, **kwargs)
