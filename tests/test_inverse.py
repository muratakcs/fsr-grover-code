"""Structural checks behind Propositions 3 and 4.

1. Assumption of Proposition 3: no job writes a cell that a later job of the
   same clock reads inside a nonlinear monomial (cells tracked by identity
   through the rotations, as in the compiler).
2. Proposition 4 (restoration paths): in the inverse obtained by reversing the
   forward schedule, the AND gates of a nonlinear update event e must follow
   those of every later nonlinear event that overwrites a cell read inside a
   monomial of e.  The longest directed path of this event graph is a lower
   bound on the AND levels of the inverse.  The script builds the graph from
   the compiled design S7 (after constant folding and dead-update elimination;
   cells are identified by their wires, which do not move), and compares the
   longest path with the measured inverse T-depth (T-depth-one AND gates).

Expected: no same-clock conflicts; path <= inverse T-depth for every program;
for Trivium and Kreyvium the path accounts for the inverse T-depth up to three
layers, whereas for the Grain ciphers it is much shorter.
Writes results/restoration_paths.json.
"""
import bisect, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from experiments import BMAX, RES, designs, instance, resolve
from qfsr import compiler as C
from qfsr.circuit import Metrics


def same_clock_conflicts(name):
    prog, key, iv, z = instance(name)
    regs, nid = {}, 0
    for r, n in prog.registers.items():
        regs[r] = list(range(nid, nid + n))
        nid += n
    out_set, conflicts = set(prog.out_clocks), 0
    for t in range(prog.nclocks):
        written = set()
        for targets, poly in prog.jobs(t, iv, t in out_set):
            nl = {regs[ref[1]][ref[2]] for mono in poly if len(mono) > 1
                  for ref in mono if ref[0] == "r"}
            conflicts += len(nl & written)
            written |= {regs[tg[1]][tg[2]] for tg in targets if tg[0] != "out"}
        for r, cells in regs.items():
            regs[r] = [cells[-1]] + cells[:-1] if prog.rotation[r] == "right" else cells[1:] + [cells[0]]
    return conflicts


def restoration_path(name, tag="S7"):
    """Longest path (in nonlinear events) of the restoration graph, and the
    measured T-depth of the inverse evaluator."""
    prog, key, iv, z = instance(name)
    ev = []
    f = C.Compiler.and_products

    def recording(self, monos, twires, hoist, main, written, bidx):
        n0 = self.n_and
        f(self, monos, twires, hoist, main, written, bidx)
        if self.n_and > n0:
            ev.append(({w for m in monos for w in m}, set(twires)))

    C.Compiler.and_products = recording
    try:
        c = C.compile_iteration(prog, iv, z, **resolve(prog, designs(name)[tag]))
    finally:
        C.Compiler.and_products = f
    writers = {}
    for k, (_, tw) in enumerate(ev):
        for w in tw:
            writers.setdefault(w, []).append(k)
    L = [1] * len(ev)
    for i in range(len(ev) - 1, -1, -1):
        best = 0
        for w in ev[i][0]:
            ks = writers.get(w, [])
            for k in ks[bisect.bisect_right(ks, i):]:
                best = max(best, L[k])
        L[i] = 1 + best
    m = Metrics()
    m.add_ops(c.Finv)
    return max(L), len(ev), m.summary()["t_depth"]


if __name__ == "__main__":
    ok, out = True, {}
    for name in BMAX:
        conf = same_clock_conflicts(name)
        path, nev, td = restoration_path(name)
        good = conf == 0 and path <= td
        if name in ("trivium", "kreyvium"):
            good &= td - path <= 3
        ok &= good
        out[name] = {"same_clock_conflicts": conf, "nonlinear_events": nev,
                     "longest_restoration_path": path, "inverse_t_depth_S7": td}
        print(f"{name:16s}: same-clock conflicts {conf}; nonlinear events {nev:5d}; "
              f"longest restoration path {path:5d}; inverse T-depth (S7) {td:5d} - "
              f"{'OK' if good else 'FAIL'}")
    json.dump(out, open(os.path.join(RES, "restoration_paths.json"), "w"), indent=1)
    sys.exit(0 if ok else 1)
