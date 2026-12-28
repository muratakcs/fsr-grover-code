"""Ciphers as in-place feedback-shift-register programs.

A program describes, for every clock, an ordered list of *jobs*
    (targets, poly)
meaning "XOR the polynomial `poly` into every target".  Targets are state
cells ('r', reg, pos) or a fresh output wire ('out',).  `poly` is a list of
monomials; a monomial is a tuple of references:
    ('r', reg, pos)            state cell at the current clock
    ('key', i)                 key bit i (key read after loading)
    ('pub', name, i, value)    public bit held in a cipher register (e.g. IV*)
The target of a state update is the cell that leaves the register in the
classical description; after the jobs the registers are rotated so that the
updated cell becomes the incoming bit.  No job reads its own targets.
"""
from dataclasses import dataclass
from typing import Callable, List


def R(reg, pos):
    return ("r", reg, pos)


@dataclass
class Program:
    name: str
    key_bits: int
    registers: dict            # reg -> length
    rotation: dict             # reg -> 'right' (ring, Trivium) or 'left' (Grain)
    init: Callable             # iv -> {reg: [('key', i) | ('const', b)]}
    nclocks: int
    out_clocks: List[int]
    jobs: Callable             # (t, iv, is_output_clock) -> [(targets, poly)]
    key_after_load: bool       # key read again after it has been loaded
    key_class: str             # 'L' (load only), 'P' (persistent K*), 'R' (re-introduced)


# --------------------------------------------------------------------- Trivium
def _trivium_like(name, kbits, init_fn, kreyvium=False, nout=None, init_clocks=1152):
    nout = nout if nout is not None else kbits + 10

    def jobs(t, iv, out):
        S = lambda p: R("S", p)
        c_lin = [(S(242),)] + ([(("key", t % 128),)] if kreyvium else [])
        js = [([S(92)], [(S(65),)]), ([S(176)], [(S(161),)]), ([S(287)], c_lin)]
        if out:
            js.append(([("out",)], [(S(92),), (S(176),), (S(287),)]))
        a_rest = [(S(90), S(91)), (S(170),)]
        if kreyvium:
            a_rest.append((("pub", "IV*", t % 128, iv[t % 128]),))
        js += [([S(92)], a_rest),
               ([S(176)], [(S(174), S(175)), (S(263),)]),
               ([S(287)], [(S(285), S(286)), (S(68),)])]
        return js

    total = init_clocks + nout
    return Program(name=name, key_bits=kbits, registers={"S": 288}, rotation={"S": "right"},
                   init=init_fn, nclocks=total, out_clocks=list(range(init_clocks, total)),
                   jobs=jobs, key_after_load=kreyvium, key_class="P" if kreyvium else "L")


def trivium(nout=None):
    def init(iv):
        s = [("const", 0)] * 288
        for i in range(80):
            s[i] = ("key", i)
            s[93 + i] = ("const", iv[i])
        s[285] = s[286] = s[287] = ("const", 1)
        return {"S": s}
    return _trivium_like("trivium", 80, init, nout=nout)


def kreyvium(nout=None):
    def init(iv):
        s = [("const", 1)] * 288
        for i in range(93):
            s[i] = ("key", i)
        for i in range(84):
            s[93 + i] = ("const", iv[i])
        for i in range(44):
            s[177 + i] = ("const", iv[84 + i])
        s[287] = ("const", 0)
        return {"S": s}
    return _trivium_like("kreyvium", 128, init, kreyvium=True, nout=nout)


# ----------------------------------------------------------------- Grain family
def _mono(reg, *idx):
    return tuple(R(reg, i) for i in idx)


def _grainv1_parts():
    N = lambda *i: _mono("N", *i)
    L = lambda *i: _mono("L", *i)
    g = [L(0)] + [N(i) for i in (62, 60, 52, 45, 37, 33, 28, 21, 14, 9)] + [
        N(63, 60), N(37, 33), N(15, 9), N(60, 52, 45), N(33, 28, 21), N(63, 45, 28, 9),
        N(60, 52, 37, 33), N(63, 60, 21, 15), N(63, 60, 52, 45, 37), N(33, 28, 21, 15, 9),
        N(52, 45, 37, 33, 28, 21)]
    x0, x1, x2, x3, x4 = R("L", 3), R("L", 25), R("L", 46), R("L", 64), R("N", 63)
    z = [N(i) for i in (1, 2, 4, 10, 31, 43, 56)] + [
        (x1,), (x4,), (x0, x3), (x2, x3), (x3, x4), (x0, x1, x2), (x0, x2, x3), (x0, x2, x4),
        (x1, x2, x4), (x2, x3, x4)]
    f = [L(i) for i in (13, 23, 38, 51, 62)]
    return g, z, f


def _grain128_parts(aead):
    N = lambda *i: _mono("N", *i)
    L = lambda *i: _mono("L", *i)
    g = [L(0)] + [N(i) for i in (26, 56, 91, 96)] + [
        N(3, 67), N(11, 13), N(17, 18), N(27, 59), N(40, 48), N(61, 65), N(68, 84)]
    if aead:
        g += [N(22, 24, 25), N(70, 78, 82), N(88, 92, 93, 95)]
    x8 = R("L", 94 if aead else 95)
    z = [N(i) for i in (2, 15, 36, 45, 64, 73, 89)] + [L(93)] + [
        (R("N", 12), R("L", 8)), (R("L", 13), R("L", 20)), (R("N", 95), R("L", 42)),
        (R("L", 60), R("L", 79)), (R("N", 12), R("N", 95), x8)]
    f = [L(i) for i in (7, 38, 70, 81, 96)]
    return g, z, f


def _grain_program(name, kbits, n, parts, init_clocks, nout, lfsr_fill):
    g, z, f = parts
    N0, L0 = R("N", 0), R("L", 0)

    def jobs(t, iv, out):
        if t < init_clocks:
            return [([N0], g), ([N0, L0], z), ([L0], f)]
        js = [([("out",)], z)] if out else []
        return js + [([N0], g), ([L0], f)]

    def init(iv):
        return {"N": [("key", i) for i in range(n)],
                "L": [("const", b) for b in list(iv) + lfsr_fill]}

    total = init_clocks + nout
    return Program(name=name, key_bits=kbits, registers={"N": n, "L": n},
                   rotation={"N": "left", "L": "left"}, init=init, nclocks=total,
                   out_clocks=list(range(init_clocks, total)), jobs=jobs,
                   key_after_load=False, key_class="L")


def grainv1(nout=None):
    return _grain_program("grainv1", 80, 80, _grainv1_parts(), 160,
                          nout if nout is not None else 90, [1] * 16)


def grain128(nout=None):
    return _grain_program("grain128", 128, 128, _grain128_parts(False), 256,
                          nout if nout is not None else 138, [1] * 32)


def grain128aead(nout=None):
    """Grain-128AEADv2: 320 clocks with output feedback, 64 clocks with output
    and key feedback (NFSR k_0..k_63, LFSR k_64..k_127), 128 clocks for the
    authentication registers, 16 clocks for the encoded |AD| = 0; message bit
    i is encrypted with y_{528+2i}."""
    nout = nout if nout is not None else 138
    g, z, f = _grain128_parts(True)
    N0, L0 = R("N", 0), R("L", 0)
    start = 528
    outs = [start + 2 * i for i in range(nout)]

    def jobs(t, iv, out):
        if t < 320:
            return [([N0], g), ([N0, L0], z), ([L0], f)]
        if t < 384:
            i = t - 320
            return [([N0], g), ([N0, L0], z), ([N0], [(("key", i),)]),
                    ([L0], f + [(("key", 64 + i),)])]
        js = [([("out",)], z)] if out else []
        return js + [([N0], g), ([L0], f)]

    def init(iv):
        return {"N": [("key", i) for i in range(128)],
                "L": [("const", b) for b in list(iv) + [1] * 31 + [0]]}

    return Program(name="grain128aead", key_bits=128, registers={"N": 128, "L": 128},
                   rotation={"N": "left", "L": "left"}, init=init, nclocks=outs[-1] + 1,
                   out_clocks=outs, jobs=jobs, key_after_load=True, key_class="R")


def grain128aead_r2(nout=None):
    """2019 (round-2) Grain-128AEAD in the setting of Anand et al.: 256 clocks
    with output feedback, 128 clocks adding k_{t-256} to the LFSR feedback,
    keystream z_i = y_{384+2i}.  Used only for the comparison with their
    published circuit."""
    nout = nout if nout is not None else 138
    g, z, f = _grain128_parts(True)
    N0, L0 = R("N", 0), R("L", 0)
    outs = [384 + 2 * i for i in range(nout)]

    def jobs(t, iv, out):
        if t < 256:
            return [([N0], g), ([N0, L0], z), ([L0], f)]
        if t < 384:
            return [([N0], g), ([L0], f + [(("key", t - 256),)])]
        js = [([("out",)], z)] if out else []
        return js + [([N0], g), ([L0], f)]

    def init(iv):
        return {"N": [("key", i) for i in range(128)],
                "L": [("const", b) for b in list(iv) + [1] * 31 + [0]]}

    return Program(name="grain128aead_r2", key_bits=128, registers={"N": 128, "L": 128},
                   rotation={"N": "left", "L": "left"}, init=init, nclocks=outs[-1] + 1,
                   out_clocks=outs, jobs=jobs, key_after_load=True, key_class="R")


PROGRAMS = {"trivium": trivium, "kreyvium": kreyvium, "grainv1": grainv1,
            "grain128": grain128, "grain128aead": grain128aead}
IV_BITS = {"trivium": 80, "kreyvium": 128, "grainv1": 64, "grain128": 96, "grain128aead": 96,
           "grain128aead_r2": 96}
COMPARISON_PROGRAMS = {"grain128aead_r2": grain128aead_r2}


def dead_writes(prog, iv):
    """Program-level backward liveness (output liveness).

    Returns (dead, stats): `dead` is the set of (clock, job index, target index)
    whose written value cannot reach any observed keystream bit, so the write can
    be omitted without changing the outputs.  Jobs are XOR-updates, so a live
    target keeps its old value live; all cells read by a job with at least one
    live target become live.  Cells are tracked by identity through rotations,
    exactly as in the compiler."""
    nid, regs = 0, {}
    for r, n in prog.registers.items():
        regs[r] = list(range(nid, nid + n))
        nid += n
    out_set = set(prog.out_clocks)
    trace = []
    for t in range(prog.nclocks):
        jobs = []
        for targets, poly in prog.jobs(t, iv, t in out_set):
            tids = [None if tg[0] == "out" else regs[tg[1]][tg[2]] for tg in targets]
            reads = {regs[ref[1]][ref[2]] for mono in poly for ref in mono if ref[0] == "r"}
            nonlin = any(len(mono) > 1 for mono in poly)
            jobs.append((tids, reads, nonlin))
        trace.append(jobs)
        for r, cells in regs.items():
            regs[r] = [cells[-1]] + cells[:-1] if prog.rotation[r] == "right" else cells[1:] + [cells[0]]
    live, dead = set(), set()
    nonlin_dead = 0
    for t in range(prog.nclocks - 1, -1, -1):
        for j in range(len(trace[t]) - 1, -1, -1):
            tids, reads, nonlin = trace[t][j]
            any_live = False
            for k, c in enumerate(tids):
                if c is None or c in live:
                    any_live = True
                else:
                    dead.add((t, j, k))
                    nonlin_dead += nonlin
            if any_live:
                live |= reads
    return dead, {"dead_writes": len(dead), "dead_nonlinear_writes": nonlin_dead}
