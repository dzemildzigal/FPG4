"""A module must define every function ONCE.

WHY THIS TEST EXISTS. On 2026-11-28 `intupd.py` carried two copies of `int_step`, `int_inject` and `_snap`.
Python keeps the LAST copy, so an edit to the first copy changed nothing, and one measurement was a no-op
that still reported a number. `weight_scale` had the same fault in the same file on the same day.

A duplicate is silent. Python does not warn. So the check is a parse of the source, not an import.
"""
import ast
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PY = HERE.parent
FILES = ["intupd.py", "l3.py", "quant.py", "model.py", "bitsrng.py", "optim.py", "runs_l10b.py"]

checks = 0
fails = 0
for name in FILES:
    path = PY / name
    if not path.exists():
        continue
    tree = ast.parse(path.read_text())
    top = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    dup = sorted({n for n in top if top.count(n) > 1})
    checks += 1
    if dup:
        fails += 1
        print(f"FAIL {name}: defined twice {dup}")
    else:
        print(f"ok   {name}: {len(top)} top level names, no duplicates")

print("")
print(f"NO_DUPLICATES {'PASS' if fails == 0 else 'FAIL'}: {checks} files, {fails} failures")
sys.exit(1 if fails else 0)
