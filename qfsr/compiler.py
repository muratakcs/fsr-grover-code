"""Compile an FSR program into one Grover iteration F . M . F^-1 . D.

Design parameters (see the paper, sections 'Key liveness' and 'Circuit techniques'):
  key_mode  'embedded' : load-only key bits are the initial state wires
            'separate' : a separate key register is copied into the state
  fold      fold public constants (IV, padding, public cipher registers)
  nonlin    'toffoli'  : 7-T in-place Toffoli for every quadratic term
            'and'      : logical-AND + measurement-based uncomputation
  and_kind  'and2' (T-depth 2, no auxiliary) or 'and1' (T-depth 1, auxiliary)
  batch     hoisting window in clocks (1 = serial)
  retain    batch indices whose hoisted AND results are kept until F^-1
  pool_min  number of ancilla wires pre-allocated to the shared pool
  aux_pool  number of clean auxiliaries pre-allocated for 'and1'
  cse       share products between monomials (product sharing)
  marker    'andtree' | 'tree' (exact-Toffoli balanced tree) | 'kg'
  eager     no hoisting, uncompute every monomial right after use (min width)
  prune     omit feedback writes that cannot reach an observed keystream bit
            (output liveness, qfsr.programs.dead_writes)
"""
from collections import Counter
from .circuit import invert


class Cell:
    __slots__ = ("const", "wire")

    def __init__(self, const=None, wire=None):
        self.const, self.wire = const, wire


class Compiled:
    pass


class Compiler:
    def __init__(self, prog, iv, *, key_mode="embedded", fold=True, nonlin="and",
                 and_kind="and2", batch=1, retain=(), pool_min=0, aux_pool=0, cse=True,
                 marker="andtree", eager=False, prune=False):
        assert nonlin in ("and", "toffoli") and marker in ("andtree", "tree", "kg")
        assert nonlin == "and" or batch == 1
        self.p, self.iv = prog, list(iv)
        self.key_mode, self.fold, self.nonlin = key_mode, fold, nonlin
        self.and_kind, self.batch, self.retain = and_kind, batch, set(retain)
        self.cse, self.marker, self.eager = cse, marker, eager
        self.prune = prune
        self.dead_stats = {"dead_writes": 0, "dead_nonlinear_writes": 0}
        assert not eager or (batch == 1 and not cse)
        self.k = prog.key_bits
        self.nwires = self.k
        self.global_free, self.pending = [], []
        for _ in range(pool_min):
            self.global_free.append(self._new())
        self.aux = [self._new() for _ in range(aux_pool)] if and_kind == "and1" else []
        self.aux_i = 0
        self.pub = {}
        self.outputs = []
        self.ands_per_batch = []
        self.hoisted_per_batch = []

    # ------------------------------------------------------------ allocation
    def _new(self):
        w = self.nwires
        self.nwires += 1
        return w

    def alloc_main(self):
        if self.pending:
            return self.pending.pop(0)
        if self.global_free:
            return self.global_free.pop(0)
        return self._new()

    def next_aux(self):
        if not self.aux:
            return None
        u = self.aux[self.aux_i % len(self.aux)]
        self.aux_i += 1
        return u

    # ------------------------------------------------------------ resolution
    def resolve(self, ref, main):
        kind = ref[0]
        if kind == "r":
            c = self.regs[ref[1]][ref[2]]
            return ("c", c.const) if c.wire is None else ("w", c.wire)
        if kind == "key":
            return ("w", ref[1])
        if kind == "pub":
            _, name, i, val = ref
            if self.fold:
                return ("c", val)
            if (name, i) not in self.pub:
                w = self.alloc_main()
                if val:
                    main.append(("x", w))
                self.pub[(name, i)] = w
            return ("w", self.pub[(name, i)])
        raise ValueError(ref)

    def fold_poly(self, poly, main):
        const, lin, monos = 0, Counter(), Counter()
        for mono in poly:
            ws, zero = set(), False
            for ref in mono:
                kind, v = self.resolve(ref, main)
                if kind == "c":
                    if v == 0:
                        zero = True
                else:
                    ws.add(v)
            if zero:
                continue
            if not ws:
                const ^= 1
            elif len(ws) == 1:
                lin[next(iter(ws))] += 1
            else:
                monos[tuple(sorted(ws))] += 1
        lin = [w for w, n in lin.items() if n % 2]
        monos = [m for m, n in monos.items() if n % 2]
        return const, lin, monos

    # ------------------------------------------------------------ evaluator
    def build_forward(self):
        p = self.p
        F = []
        self.regs = {}
        init = p.init(self.iv)
        for reg, entries in init.items():
            cells = []
            for e in entries:
                if e[0] == "key":
                    if self.key_mode == "embedded" and not p.key_after_load:
                        cells.append(Cell(wire=e[1]))
                    else:
                        w = self.alloc_main()
                        F.append(("cx", e[1], w))
                        cells.append(Cell(wire=w))
                elif self.fold:
                    cells.append(Cell(const=e[1]))
                else:
                    w = self.alloc_main()
                    if e[1]:
                        F.append(("x", w))
                    cells.append(Cell(wire=w))
            self.regs[reg] = cells
        self.global_free.extend(self.pending)
        self.pending = []
        out_set = set(p.out_clocks)
        dead = set()
        if self.prune:                       # output liveness: omit dead feedback writes
            from .programs import dead_writes
            dead, self.dead_stats = dead_writes(p, self.iv)
        bidx = 0
        for b0 in range(0, p.nclocks, self.batch):
            hoist, main = [], []
            written = set()
            self.n_and = self.n_hoist = 0
            for t in range(b0, min(b0 + self.batch, p.nclocks)):
                for j, (targets, poly) in enumerate(p.jobs(t, self.iv, t in out_set)):
                    if dead:
                        targets = [tg for k, tg in enumerate(targets) if (t, j, k) not in dead]
                        if not targets:
                            continue
                    self.job(targets, poly, hoist, main, written, bidx)
                self.rotate()
            hoist = self.layer(hoist)
            if self.and_kind == "and1":
                hoist, main = self.assign_aux(hoist, main)
            F.extend(hoist)
            F.extend(main)
            self.global_free.extend(self.pending)
            self.pending = []
            self.ands_per_batch.append(self.n_and)
            self.hoisted_per_batch.append(self.n_hoist)
            bidx += 1
        self.nbatches = bidx
        return F

    def layer(self, ands):
        """Order hoisted ANDs in conflict-free layers.  Logical ANDs with fresh
        targets commute exactly, so any order respecting producer->consumer
        dependencies is equivalent; layering exposes the parallelism to the
        dependency-based depth model."""
        layer_of, busy, out = {}, [], []
        for op in ands:
            a, b, t, u = op[1:5]
            lo = max(layer_of.get(a, -1), layer_of.get(b, -1)) + 1
            ws = {a, b, t} | ({u} if u is not None else set())
            L = lo
            while L < len(busy) and busy[L] & ws:
                L += 1
            if L == len(busy):
                busy.append(set())
                out.append([])
            busy[L] |= ws
            out[L].append(op)
            layer_of[t] = L
        self._layers = [i for i, lay in enumerate(out) for _ in lay]
        return [op for lay in out for op in lay]

    def assign_aux(self, hoist, main):
        """T-depth-1 ANDs: give every AND in a hoisted layer its own clean
        auxiliary (re-used across layers); main-sequence ANDs use round robin."""
        amap, out, slot, cur = {}, [], 0, None
        for op, lay in zip(hoist, self._layers):
            if lay != cur:
                cur, slot = lay, 0
            while slot >= len(self.aux):
                self.aux.append(self._new())
            u = self.aux[slot]
            slot += 1
            amap[op[3]] = u
            out.append(op[:4] + (u,))
        new_main = []
        for op in main:
            if op[0] == "and":
                if not self.aux:
                    self.aux.append(self._new())
                u = self.next_aux()
                amap[op[3]] = u
                op = op[:4] + (u,)
            elif op[0] == "unand":
                op = op[:4] + (amap[op[3]],)
            new_main.append(op)
        return out, new_main

    def rotate(self):
        for reg, cells in self.regs.items():
            if self.p.rotation[reg] == "right":
                self.regs[reg] = [cells[-1]] + cells[:-1]
            else:
                self.regs[reg] = cells[1:] + [cells[0]]

    def job(self, targets, poly, hoist, main, written, bidx):
        const, lin, monos = self.fold_poly(poly, main)
        quantum = bool(lin or monos)
        twires = []
        folded = set()       # new wires whose load already includes the job constant
        for tg in targets:
            if tg[0] == "out":
                w = self.alloc_main()
                self.outputs.append(w)
                twires.append(w)
                continue
            cell = self.regs[tg[1]][tg[2]]
            if cell.wire is None:
                if not quantum:
                    cell.const ^= const
                    continue
                w = self.alloc_main()
                if cell.const ^ const:          # load (cell value XOR job constant) once
                    main.append(("x", w))
                folded.add(w)
                cell.wire, cell.const = w, None
            twires.append(cell.wire)
        if not twires:
            return
        for w in twires:
            if const and w not in folded:
                main.append(("x", w))
            for l in lin:
                main.append(("cx", l, w))
        if monos:
            if self.nonlin == "and":
                self.and_products(monos, twires, hoist, main, written, bidx)
            else:
                self.toffoli_products(monos, twires, main)
        written.update(twires)

    # -- logical-AND realisation with sharing and hoisting
    def and_products(self, monos, twires, hoist, main, written, bidx):
        avail = {}           # frozenset(wires) -> (wire, hoisted)
        created = []         # (a, b, p, u, hoisted)

        def stable(w):
            return (not self.eager) and w not in written

        def get(K):
            if len(K) == 1:
                w = next(iter(K))
                return w, stable(w)
            return avail[K]

        for mono in sorted(monos, key=len):
            rem, factors = set(mono), []
            while rem:
                best = None
                if self.cse:
                    for K in avail:
                        if K <= rem and (best is None or len(K) > len(best)):
                            best = K
                if best is None:
                    best = frozenset([min(rem)])
                factors.append(best)
                rem -= best
            while len(factors) > 1:
                nxt = []
                for i in range(0, len(factors) - 1, 2):
                    K = factors[i] | factors[i + 1]
                    if K not in avail:
                        (a, ha), (b, hb) = get(factors[i]), get(factors[i + 1])
                        h = ha and hb
                        pw = self._alloc() if h else self.alloc_main()
                        u = None
                        (hoist if h else main).append(("and", a, b, pw, u))
                        avail[K] = (pw, h)
                        created.append((a, b, pw, u, h))
                        self.n_and += 1
                        self.n_hoist += h
                    nxt.append(K)
                if len(factors) % 2:
                    nxt.append(factors[-1])
                factors = nxt
            pw = avail[frozenset(mono)][0]
            for w in twires:
                main.append(("cx", pw, w))
            if self.eager:                      # minimum width: uncompute at once
                for a, b, q, u, h in reversed(created):
                    main.append(("unand", a, b, q, u))
                    self.pending.append(q)
                created.clear()
                avail.clear()
        keep = bidx in self.retain
        for a, b, pw, u, h in reversed(created):
            if h and keep:
                continue
            main.append(("unand", a, b, pw, u))
            self.pending.append(pw)

    # -- Toffoli realisation (reference designs)
    def toffoli_products(self, monos, twires, main):
        def xor_mono(m, tgt):
            if len(m) == 2:
                main.append(("ccx", m[0], m[1], tgt))
                return
            chain, prev = [], m[0]
            for v in m[1:-1]:
                a = self.alloc_main()
                main.append(("ccx", prev, v, a))
                chain.append((prev, v, a))
                prev = a
            main.append(("ccx", prev, m[-1], tgt))
            for c in reversed(chain):
                main.append(("ccx",) + c)
                self.pending.append(c[2])

        if len(twires) == 1:
            for m in monos:
                xor_mono(m, twires[0])
            return
        tmp = self.alloc_main()
        for m in monos:
            xor_mono(m, tmp)
        for w in twires:
            main.append(("cx", tmp, w))
        for m in reversed(monos):
            xor_mono(m, tmp)
        self.pending.append(tmp)

    def _alloc(self):
        """Wire from the shared pool (hoisted products, marker and diffusion)."""
        return self.global_free.pop(0) if self.global_free else self._new()

    # ------------------------------------------------------------ marker / diffusion
    def _free(self, w):
        self.global_free.append(w)

    def phase_and_tree(self, ws, ops):
        """Apply (-1)^{prod ws} with logical ANDs and measurement uncomputation."""
        if len(ws) == 1:
            ops.append(("z", ws[0]))
            return
        made = []

        def prod(xs):
            if len(xs) == 1:
                return xs[0]
            h = len(xs) // 2
            a, b = prod(xs[:h]), prod(xs[h:])
            pw = self._alloc()
            u = self.next_aux() if self.and_kind == "and1" else None
            ops.append(("and", a, b, pw, u))
            made.append((a, b, pw, u))
            return pw

        h = len(ws) // 2
        a, b = prod(ws[:h]), prod(ws[h:])
        ops.append(("cz", a, b))
        for a, b, pw, u in reversed(made):
            ops.append(("unand", a, b, pw, u))
            self._free(pw)

    def mcx_tree(self, ctrls, tgt, ops):
        """Exact-Toffoli balanced tree: n-2 scratch wires, 2n-3 Toffolis."""
        made = []

        def conj(xs):
            if len(xs) == 1:
                return xs[0]
            h = (len(xs) + 1) // 2
            a, b = conj(xs[:h]), conj(xs[h:])
            pw = self._alloc()
            ops.append(("ccx", a, b, pw))
            made.append((a, b, pw))
            return pw

        h = (len(ctrls) + 1) // 2
        a, b = conj(ctrls[:h]), conj(ctrls[h:])
        ops.append(("ccx", a, b, tgt))
        for m in reversed(made):
            ops.append(("ccx",) + m)
            self._free(m[2])

    def mcx_kg(self, ctrls, tgt, ops):
        from .kg import kg_mcx_gates
        a1, a2 = self._alloc(), self._alloc()
        ops.append(("raw", kg_mcx_gates(ctrls, tgt, a1, a2)))
        self._free(a1)
        self._free(a2)

    def multi_controlled(self, ctrls, tgt, ops):
        if self.marker == "tree":
            self.mcx_tree(ctrls, tgt, ops)
        else:
            self.mcx_kg(ctrls, tgt, ops)

    def build_marker(self, zstar):
        ops = []
        masks = [w for w, z in zip(self.outputs, zstar) if z == 0]
        ops += [("x", w) for w in masks]
        if self.marker == "andtree":
            self.phase_and_tree(list(self.outputs), ops)
        else:
            tgt = self._alloc()
            ops += [("x", tgt), ("h", tgt)]
            self.multi_controlled(list(self.outputs), tgt, ops)
            ops += [("h", tgt), ("x", tgt)]
            self._free(tgt)
        ops += [("x", w) for w in masks]
        return ops

    def build_diffusion(self):
        key = list(range(self.k))
        ops = [("h", q) for q in key] + [("x", q) for q in key]
        if self.marker == "andtree":
            self.phase_and_tree(key, ops)
        else:
            last = key[-1]
            ops.append(("h", last))
            self.multi_controlled(key[:-1], last, ops)
            ops.append(("h", last))
        ops += [("x", q) for q in key] + [("h", q) for q in key]
        return ops


def compile_iteration(prog, iv, zstar, **kw):
    c = Compiler(prog, iv, **kw)
    F = c.build_forward()
    M = c.build_marker(zstar)
    Finv = [invert(op) for op in reversed(F)]
    D = c.build_diffusion()
    out = Compiled()
    out.F, out.M, out.Finv, out.D = F, M, Finv, D
    out.outputs, out.k, out.compiler = c.outputs, c.k, c
    out.nwires = c.nwires
    out.ands_per_batch = c.ands_per_batch
    out.hoisted_per_batch = c.hoisted_per_batch
    out.nbatches = c.nbatches
    out.dead_stats = c.dead_stats
    return out
