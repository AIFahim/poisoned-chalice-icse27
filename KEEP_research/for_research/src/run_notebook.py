"""Execute a .ipynb's code cells in order, in one process. No nbconvert dependency.

Validates that the SUBMITTED artifact runs -- not a .py copy of it -- which is what Stage 2
re-executes. Cells run in sequence sharing one namespace, as a notebook kernel would.
"""
import json, sys, traceback
nb=json.load(open(sys.argv[1]))
cells=[ "".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code" ]
print(f"[nbrun] {len(cells)} code cells", flush=True)
g={"__name__":"__main__"}
for i,src in enumerate(cells):
    print(f"[nbrun] --- cell {i} ---", flush=True)
    try:
        exec(compile(src, f"cell{i}", "exec"), g)
    except Exception:
        traceback.print_exc(); print(f"[nbrun] FAILED at cell {i}", flush=True); sys.exit(1)
print("[nbrun] ALL CELLS OK", flush=True)
