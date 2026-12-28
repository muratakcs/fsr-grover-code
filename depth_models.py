"""Sensitivity of full depth to the treatment of classically controlled gates.

The reported full depth counts a classically controlled CZ as one layer (a
native CZ, as Qiskit's depth() counts an if_test block) and serialises the
corrections of one measurement through the measured wire.  This script
recomputes the full iteration depth of the selected designs with the CZ
expanded into H, CX, H (three layers), once with serialised and once with
read-only use of the classical outcome.  Writes results/depth_models.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import designs, instance, resolve, PROGRAMS, RES
from qfsr.compiler import compile_iteration
from qfsr.circuit import Metrics

class Elem(Metrics):
    """Conditional CZ expanded into H, CX, H (three layers).  readonly=True lets
    corrections read the measurement result without serialising on it."""
    def __init__(self, readonly):
        super().__init__(); self.readonly = readonly
    def _dep2(self, qs, cond):
        start = max([self.dp[q] for q in qs] + ([self.dp[cond]] if cond is not None else []))
        tstart = max([self.td[q] for q in qs] + ([self.td[cond]] if cond is not None else []))
        for q in qs:
            self.dp[q] = start + 1; self.td[q] = tstart
        if cond is not None and not self.readonly:
            self.dp[cond] = start + 1; self.td[cond] = tstart
    def add(self, g):
        k = g[0]
        if k == "cz_if":
            a, b, m = g[1:]
            self.wires.update((a, b))
            self._dep2((b,), m); self._dep2((a, b), m); self._dep2((b,), m)
            return
        if k == "x_if":
            q, m = g[1:]
            self.wires.add(q)
            self._dep2((q,), m if m != q else None)
            return
        super().add(g)

out = {}
for name in PROGRAMS:
    prog, key, iv, z = instance(name)
    for tag in ("S0", "P", "Wa", "Wb", "S7", "S8"):
        c = compile_iteration(prog, iv, z, **resolve(prog, designs(name)[tag]))
        ms = [Metrics(), Elem(False), Elem(True)]
        for ops in (c.F, c.M, c.Finv, c.D):
            for m in ms:
                m.add_ops(ops)
        d = [m.summary()["depth"] for m in ms]
        t = [m.summary()["t_depth"] for m in ms]
        out[f"{name}/{tag}"] = {"block": d[0], "elem_serial": d[1], "elem_readonly": d[2], "tdepth": t}
        print(f"{name:13s} {tag:3s} depth block {d[0]:7d} elem-serial {d[1]:7d} ({d[1]/d[0]:.3f}) elem-readonly {d[2]:7d} ({d[2]/d[0]:.3f})  T-depth {t}")
json.dump(out, open(os.path.join(RES, "depth_models.json"), "w"), indent=1)
