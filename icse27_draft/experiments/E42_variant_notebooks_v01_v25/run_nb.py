"""Execute the BUILT notebook's code cells in a fresh namespace (no repo modules importable)."""
import json, sys
nb = json.load(open(sys.argv[1])); g = {"__name__": "__nbtest__"}
for c in nb["cells"]:
    if c["cell_type"] == "code":
        exec(compile(c["source"], "cell", "exec"), g)
