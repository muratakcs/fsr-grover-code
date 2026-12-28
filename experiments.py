"""Run all experiments of the paper and write results/*.json, LaTeX tables and
figures.

Usage: python experiments.py [option]
  (none)             full run: designs, trade-offs, IV variation, physical
                     estimates, comparison, Grover costs (--fast: 5 IVs, not 20)
  --tables-only      rebuild every table and figure from results/*.json
  --physical-only    surface-code estimates only (needs results/designs.json)
  --comparison-only  oracle comparison with Chakraborty et al. and Anand et al.
  --latency-only     full depth for measurement feed-forward latency L = 1, 10, 100
"""
import json, math, os, random, sys, time

from qfsr.programs import PROGRAMS, IV_BITS, COMPARISON_PROGRAMS
ALL_PROGRAMS = {**PROGRAMS, **COMPARISON_PROGRAMS}
from qfsr.compiler import compile_iteration
from qfsr.circuit import Metrics
from qfsr.ciphers import keystream

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
# Tables and figures go into the paper sources when they sit next to the code
# (../paper) and into output/ otherwise, as in the code-only release.
PAPER = os.path.join(HERE, "..", "paper")
if not os.path.isdir(PAPER):
    PAPER = os.path.join(HERE, "output")
for _sub in ("tables", "figures"):
    os.makedirs(os.path.join(PAPER, _sub), exist_ok=True)

# Largest hoisting window for which every AND can be hoisted (Proposition 3 of
# the paper; tight, see tests/test_window.py).
BMAX = {"trivium": 82, "kreyvium": 82, "grainv1": 16, "grain128": 33, "grain128aead": 33,
        "grain128aead_r2": 33}
# Figure markers per cipher.
MARKS = {"trivium": "o", "kreyvium": "s", "grainv1": "^", "grain128": "D", "grain128aead": "v"}
# No creation date in the PDF figures, so that they are reproducible byte for byte.
PDF_META = {"CreationDate": None}
NAMES = {"trivium": "Trivium", "kreyvium": "Kreyvium", "grainv1": "Grain v1",
         "grain128": "Grain-128", "grain128aead": "Grain-128AEADv2",
         "grain128aead_r2": "Grain-128AEAD (2019)"}


def designs(name):
    B = BMAX[name]
    base = dict(key_mode="separate", fold=False, nonlin="toffoli", marker="tree")
    d = {}
    d["S0"] = dict(base)                                          # separate-key reference
    d["S1"] = dict(base, key_mode="embedded")                     # + key embedding
    d["S2"] = dict(d["S1"], fold=True)                            # + constant folding
    d["S3"] = dict(d["S2"], prune=True)                           # + dead-update elimination
    d["S4"] = dict(d["S3"], nonlin="and", marker="andtree", cse=False)  # + AND / measurement uncompute
    d["S5"] = dict(d["S4"], cse=True)                             # + product sharing
    d["S6"] = dict(d["S5"], batch=B)                              # + hoisting window
    d["S7"] = dict(d["S6"], and_kind="and1")                      # + T-depth-1 AND
    d["S8"] = dict(d["S7"], retain="all")                         # + retained AND results
    d["P"] = dict(d["S1"], marker="kg")                           # Embedded+KG (S1 with Khattar-Gidney marker/diffusion)
    d["Wa"] = dict(d["S5"], marker="kg")                          # narrow, shared products
    d["Wb"] = dict(d["S4"], marker="kg", eager=True)              # narrowest, eager uncompute
    return d


def pick_w(r):
    """Minimum-width design: the narrower of Wa/Wb, ties broken by T-depth."""
    a, b = r["Wa"], r["Wb"]
    return "Wa" if (a["width"], a["t_depth"]) <= (b["width"], b["t_depth"]) else "Wb"


def instance(name, seed=1):
    rng = random.Random(f"{name}-{seed}")
    prog = ALL_PROGRAMS[name]()
    key = [rng.randrange(2) for _ in range(prog.key_bits)]
    iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
    z = keystream(name, key, iv, len(prog.out_clocks))
    return prog, key, iv, z


def resolve(prog, cfg):
    cfg = dict(cfg)
    cfg.pop("tag", None)              # label added by tests/test_circuits.py
    if cfg.get("retain") == "all":
        cfg["retain"] = range(math.ceil(prog.nclocks / cfg.get("batch", 1)))
    return cfg


def measure(prog, iv, z, cfg):
    c = compile_iteration(prog, iv, z, **resolve(prog, cfg))
    tot = Metrics()
    parts = {}
    for nm, ops in (("F", c.F), ("M", c.M), ("Finv", c.Finv), ("D", c.D)):
        m = Metrics()
        m.add_ops(ops)
        tot.add_ops(ops)
        parts[nm] = m.summary()
    s = tot.summary()
    s["parts"] = parts
    s["ands"] = sum(c.ands_per_batch)
    s["hoisted"] = sum(c.hoisted_per_batch)
    s["ands_per_batch"] = c.ands_per_batch
    s["outputs"] = len(c.outputs)
    s["dead"] = c.dead_stats
    orc = Metrics()
    for ops in (c.F, c.M, c.Finv):
        orc.add_ops(ops)
    s["oracle"] = orc.summary()
    s["oracle"]["n_nonlin_eval"] = sum(1 for o in c.F + c.Finv if o[0] in ("ccx", "and"))
    s["oracle"]["n_ccx"] = sum(1 for o in c.F + c.M + c.Finv if o[0] == "ccx")
    s["oracle"]["n_and"] = sum(1 for o in c.F + c.M + c.Finv if o[0] == "and")
    s["oracle"]["magic"] = (4 * s["oracle"]["n_ccx"] + 4 * s["oracle"]["n_and"] +
                            s["oracle"]["t"] - 7 * s["oracle"]["n_ccx"] - 4 * s["oracle"]["n_and"])
    allops = c.F + c.M + c.Finv + c.D
    s["n_ccx"] = sum(1 for o in allops if o[0] == "ccx")
    s["n_and"] = sum(1 for o in allops if o[0] == "and")
    s["t_other"] = s["t"] - 7 * s["n_ccx"] - 4 * s["n_and"]     # T gates of the KG blocks
    return s


# ------------------------------------------------------------------ physical estimates
def physical(k, s, qubit="qubit_gate_ns_e3"):
    """Surface-code estimate with Microsoft's resource estimator (qsharp.estimator,
    logical-counts input, default PSSPC layout).  One iteration is estimated with
    the per-iteration error budget 0.001/I implied by a complete serial search of
    I iterations; search runtime = I x iteration runtime (computed in floating
    point to avoid the 64-bit overflow of whole-search counts).  Toffolis are
    charged as CCZ, logical ANDs as CCiX (four T states each), remaining T gates
    individually, plus every mid-circuit measurement."""
    from qsharp.estimator import LogicalCounts, EstimatorParams
    I = math.floor(math.pi / 4 * 2 ** (k / 2))
    lc = LogicalCounts({"numQubits": s["width"], "tCount": s["t_other"], "cczCount": s["n_ccx"],
                        "ccixCount": s["n_and"], "measurementCount": s["measurements"],
                        "rotationCount": 0, "rotationDepth": 0})
    p = EstimatorParams()
    p.qubit_params.name = qubit
    p.error_budget = 0.001 / I
    q = p.qec_scheme                     # default surface code, larger distance cap
    q.name = "surface_code"
    q.error_correction_threshold = 0.01
    q.crossing_prefactor = 0.03
    q.logical_cycle_time = "(4 * twoQubitGateTime + 2 * oneQubitMeasurementTime) * codeDistance"
    q.physical_qubits_per_logical_qubit = "2 * codeDistance * codeDistance"
    q.max_code_distance = 99
    d = lc.estimate(p).data()
    pc = d["physicalCounts"]
    yr = 1e9 * 3600 * 24 * 365.25
    return {"physical_qubits": pc["physicalQubits"], "iteration_runtime_ns": pc["runtime"],
            "search_log2_years": math.log2(pc["runtime"] * I / yr),
            "code_distance": d["logicalQubit"]["codeDistance"],
            "logical_qubits": pc["breakdown"]["algorithmicLogicalQubits"],
            "t_states_per_iteration": pc["breakdown"]["numTstates"],
            "t_factories": pc["breakdown"]["numTfactories"],
            "logical_depth": pc["breakdown"]["logicalDepth"]}


def run_physical(res):
    out = {}
    for name in PROGRAMS:
        k = PROGRAMS[name]().key_bits
        out[name] = {}
        for tag in ["CKB", "S0", "P", "W", "S7", "S8"]:
            if tag not in res[name]:
                continue
            for qb in ("qubit_gate_ns_e3", "qubit_gate_ns_e4"):
                out[name].setdefault(tag, {})[qb] = physical(k, res[name][tag], qb)
        print(name, {t: (v["qubit_gate_ns_e3"]["physical_qubits"], round(v["qubit_gate_ns_e3"]["search_log2_years"], 1))
                     for t, v in out[name].items()}, flush=True)
    return out


# Published oracle figures (Grover oracle F, compare, F^-1; no diffusion).
PUBLISHED = {
    "trivium": dict(src="chakraborty2025", note="Tables 7--8", qubits=642, nonlin=7452, t=54960,
                    t_depth=29808, depth=244204, magic=4 * 7452 + (32 * 90 - 84)),
    "grainv1": dict(src="anand2020", note="Tables 1--2", qubits=347, nonlin=2 * 15500, t=219796,
                    t_depth=124000, depth=149772, magic=4 * 2 * 15500 + (32 * 90 - 84)),
    "grain128aead_r2": dict(src="anand2020", note="Tables 1--2", qubits=532, nonlin=2 * 18116, t=257956,
                            t_depth=144928, depth=151902, magic=4 * 2 * 18116 + (32 * 138 - 84)),
}


def run_comparison():
    """Oracle-level comparison with the published FSR oracles."""
    out = {}
    for name in ("trivium", "grainv1", "grain128aead_r2"):
        prog, key, iv, z = instance(name)
        rows = {}
        for tag in ("S0", "P", "Wa", "Wb", "S7", "S8"):
            rows[tag] = measure(prog, iv, z, designs(name)[tag])
        w = pick_w(rows)
        rows["W"] = rows[w]
        out[name] = {t: dict(r["oracle"], chosen=(w if t == "W" else t)) for t, r in rows.items()}
        print("comparison", name, {t: (v["width"], v["n_nonlin_eval"], v["magic"], v["t_depth"])
                                   for t, v in out[name].items()}, flush=True)
    ckb = json.load(open(os.path.join(RES, "ckb_baseline.json")))["oracle"]
    ckb.update(n_nonlin_eval=7452, magic=4 * 7452 + ckb["t"] - 7 * 7452)
    out["trivium"]["CKB"] = ckb
    return out


def run_latency(Ls=(1, 10, 100)):
    """Full depth of one iteration when a measurement plus classical
    feed-forward costs L layers (L = 1 is the default model)."""
    out = {}
    for name in PROGRAMS:
        prog, key, iv, z = instance(name)
        out[name] = {}
        for tag in ("S0", "W", "S7", "S8"):
            cfg = designs(name)[tag] if tag != "W" else None
            if tag == "W":
                r = json.load(open(os.path.join(RES, "designs.json")))[name]["W"]["chosen"]
                cfg = designs(name)[r]
            c = compile_iteration(prog, iv, z, **resolve(prog, cfg))
            row = {}
            for L in Ls:
                m = Metrics(meas_latency=L)
                for ops in (c.F, c.M, c.Finv, c.D):
                    m.add_ops(ops)
                row[str(L)] = m.summary()["depth"]
            out[name][tag] = row
        print(name, out[name], flush=True)
    return out


def write_latency_table(lat):
    L = []
    for name, rows in lat.items():
        cells = []
        for tag in ("S0", "W", "S7", "S8"):
            r = rows[tag]
            cells.append(f"{fmt(r['1'])} / {fmt(r['10'])} / {fmt(r['100'])}")
        L.append(f"{NAMES[name]} & " + " & ".join(cells) + "\\\\")
    open(os.path.join(PAPER, "tables", "latency.tex"), "w").write("\n".join(L) + "\n")


def write_comparison_table(comp):
    L = []
    lab = {"PUB": "reported", "CKB": "measured", "S0": "Reference S0", "P": "Embedded+KG",
           "W": "Min. width", "S7": "Garbage-free", "S8": "Min. $T$-depth"}
    cites = {"chakraborty2025": "CIB~\\cite{chakraborty2025}", "anand2020": "Anand et al.~\\cite{anand2020}"}
    for name in ("trivium", "grainv1", "grain128aead_r2"):
        pub = PUBLISHED[name]
        L.append(f"{NAMES[name]} & {cites[pub['src']]}, reported & {fmt(pub['qubits'])} & {fmt(pub['nonlin'])} & "
                 f"{fmt(pub['t'])} & {fmt(pub['magic'])} & {fmt(pub['t_depth'])}$^\\dagger$ & {fmt(pub['depth'])}$^\\ddagger$\\\\")
        rows = comp[name]
        order = ((["CKB"] if name == "trivium" else []) + ["S0", "P", "W"] +
                 (["Wa"] if rows["Wa"]["n_nonlin_eval"] != rows["W"]["n_nonlin_eval"] else []) + ["S7", "S8"])
        for tag in order:
            r = rows[tag]
            label = {"CKB": "CIB, measured", "Wa": "Narrow, shared products"}.get(tag, lab.get(tag))
            L.append(f" & {label} & {fmt(r['width'])} & {fmt(r['n_nonlin_eval'])} & {fmt(r['t'])} & "
                     f"{fmt(r['magic'])} & {fmt(r['t_depth'])} & {fmt(r['depth'])}\\\\")
        L.append(r"\addlinespace")
    open(os.path.join(PAPER, "tables", "comparison.tex"), "w").write("\n".join(L[:-1]) + "\n")


def ckb_row():
    """Measured reconstruction of the Chakraborty-Islam-Baksi Trivium iteration.

    The circuit does not depend on our compiler.  It is rebuilt from the
    authors' public code when GitHub is reachable; otherwise the measurement
    cached in results/ckb_row.json (written by an earlier run) is used."""
    cache = os.path.join(RES, "ckb_row.json")
    try:
        s = _ckb_row_compute()
        json.dump(s, open(cache, "w"), indent=1)
        return s
    except Exception as e:                      # e.g. no network access to GitHub
        if os.path.exists(cache):
            print("CIB code not reachable (%s); using cached measurement" % type(e).__name__, flush=True)
            return json.load(open(cache))
        raise


def _ckb_row_compute():
    from baselines.ckb import build, measure as ckb_measure
    qc = build(with_diffuser=True)
    s = ckb_measure(qc)
    s.update(n_ccx=7452, n_and=0, t_other=s["t"] - 7 * 7452, outputs=90,
             swaps=sum(1 for i in qc.data if i.operation.name == "swap"),
             parts={}, ands=0, hoisted=0, ands_per_batch=[])
    oracle = ckb_measure(build(with_diffuser=False))
    s["oracle_only"] = oracle
    return s


# ------------------------------------------------------------------ Grover cost
def grover_cost(k, s, maxdepth=None, depth_key="depth"):
    """log2 costs of a full Grover key search (single target, Jaques et al.)."""
    I = math.floor(math.pi / 4 * 2 ** (k / 2))
    G, D, W = s["gates"], s[depth_key], s["width"]
    lg = math.log2
    out = {"iters": lg(I), "G": lg(I) + lg(G), "T": lg(I) + lg(s["t"]), "D": lg(I) + lg(D), "W": lg(W),
           "DW": lg(I) + lg(D) + lg(W), "S": 0.0}
    if maxdepth is not None and out["D"] > maxdepth:
        e = out["D"] - maxdepth                   # log2 sqrt(S)
        out.update(S=2 * e, G=out["G"] + e, D=float(maxdepth), W=lg(W) + 2 * e,
                   DW=maxdepth + lg(W) + 2 * e)
    return out


# ------------------------------------------------------------------ experiments
def run_designs():
    res = {}
    for name in PROGRAMS:
        prog, key, iv, z = instance(name)
        res[name] = {}
        for tag, cfg in designs(name).items():
            t0 = time.time()
            res[name][tag] = measure(prog, iv, z, cfg)
            print(f"{name:13s} {tag}: W={res[name][tag]['width']:5d} T={res[name][tag]['t']:7d} "
                  f"Td={res[name][tag]['t_depth']:6d} D={res[name][tag]['depth']:6d} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        res[name]["W"] = dict(res[name][pick_w(res[name])], chosen=pick_w(res[name]))
    res["trivium"]["CKB"] = ckb_row()
    print("trivium CKB:", {k: v for k, v in res["trivium"]["CKB"].items() if not isinstance(v, (dict, list))})
    return res


def run_tradeoffs():
    """Width/T-depth trade-offs: hoisting window sweep (garbage free) and
    retention sweep at the maximal window (batches with fewest ANDs first)."""
    res = {}
    for name in PROGRAMS:
        prog, key, iv, z = instance(name)
        base = dict(designs(name)["S7"])
        pts = []
        Bs, B = [], 1
        while B < BMAX[name]:
            Bs.append(B)
            B *= 2
        for B in Bs + [BMAX[name]]:
            s = measure(prog, iv, z, dict(base, batch=B))
            pts.append(dict(kind="window", B=B, g=0, width=s["width"], t=s["t"],
                            t_depth=s["t_depth"], depth=s["depth"], gates=s["gates"]))
        B = BMAX[name]
        s0 = measure(prog, iv, z, dict(base, batch=B))
        order = sorted(range(len(s0["ands_per_batch"])), key=lambda i: s0["ands_per_batch"][i])
        nb = len(order)
        gs = sorted(set([0, 1, 2, nb // 8, nb // 4, nb // 2, 3 * nb // 4, nb]))
        for g in gs:
            s = measure(prog, iv, z, dict(base, batch=B, retain=order[:g]))
            pts.append(dict(kind="retain", B=B, g=g, nb=nb, width=s["width"], t=s["t"],
                            t_depth=s["t_depth"], depth=s["depth"], gates=s["gates"]))
        res[name] = pts
        print(f"{name}: {len(pts)} trade-off points", flush=True)
    return res


def run_iv_variation(n=20):
    """T-count of design S5 over random IVs (constant folding depends on the IV)."""
    res = {}
    for name in PROGRAMS:
        prog = PROGRAMS[name]()
        ts = []
        for i in range(n):
            rng = random.Random(f"iv-{name}-{i}")
            iv = [rng.randrange(2) for _ in range(IV_BITS[name])]
            z = [0] * len(prog.out_clocks)
            ts.append(measure(prog, iv, z, designs(name)["S5"])["t"])
        res[name] = dict(min=min(ts), max=max(ts), mean=sum(ts) / n)
        print(name, res[name], flush=True)
    return res


# ------------------------------------------------------------------ LaTeX output
def fmt(x):
    return f"{x:,}".replace(",", "{,}")


ABL = [("S0", "Separate key, Toffoli (reference)"), ("S1", "+ key embedding"),
       ("S2", "+ public-constant folding"), ("S3", "+ dead-update elimination"),
       ("S4", "+ AND / measurement uncompute"), ("S5", "+ product sharing"),
       ("S6", "+ hoisting window $B$"), ("S7", "+ $T$-depth-1 AND"),
       ("S8", "+ retained AND results")]


def write_tables(res, trade, ivvar):
    os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
    # ablation table (all ciphers)
    L = []
    for name in PROGRAMS:
        r = res[name]
        L.append(r"\midrule" + "\n" + r"\multicolumn{7}{@{}l}{\textbf{" + NAMES[name] + "} " +
                 f"($k={PROGRAMS[name]().key_bits}$, $\\ell={r['S0']['outputs']}$, $B^\\star={BMAX[name]}$)" + r"}\\")
        for tag, label in ABL:
            s = r[tag]
            L.append(f"{tag} & {label} & {fmt(s['width'])} & {fmt(s['cx'])} & {fmt(s['t'])} & "
                     f"{fmt(s['t_depth'])} & {fmt(s['depth'])}\\\\")
    open(os.path.join(PAPER, "tables", "ablation.tex"), "w").write("\n".join(L) + "\n")

    # compact comparison: CIB, reference, Embedded+KG, min. width, garbage-free, min. T-depth
    sel = [("CKB", "CIB (measured)"), ("S0", "Reference"), ("P", "Embedded+KG"), ("W", "Min. width"),
           ("S7", "Garbage-free"), ("S8", "Min. $T$-depth")]
    L = []
    for name in PROGRAMS:
        r = res[name]
        first = True
        for tag, label in sel:
            if tag not in r:
                continue
            s = r[tag]
            nm = NAMES[name] if first else ""
            first = False
            mst = 4 * s["n_ccx"] + 4 * s["n_and"] + s["t_other"]     # magic states, CCZ/CCiX = 4
            L.append(f"{nm} & {label} & {fmt(s['width'])} & {fmt(s['t'])} & {fmt(mst)} & {fmt(s['t_depth'])} & "
                     f"{fmt(s['depth'])} & {fmt(s['gates'])} & {fmt(s['measurements'])}\\\\")
        L.append(r"\addlinespace")
    open(os.path.join(PAPER, "tables", "designs.tex"), "w").write("\n".join(L[:-1]) + "\n")

    # Grover cost table
    L = []
    for name in PROGRAMS:
        k = PROGRAMS[name]().key_bits
        first = True
        for tag, label in [("CKB", "CIB (measured)"), ("S0", "Reference"), ("W", "Min. width"),
                           ("S7", "Garbage-free"), ("S8", "Min. $T$-depth")]:
            if tag not in res[name]:
                continue
            s = res[name][tag]
            g = grover_cost(k, s)
            gt = grover_cost(k, s, depth_key="t_depth")
            m40 = grover_cost(k, s, maxdepth=40)
            m64 = grover_cost(k, s, maxdepth=64)
            nm = NAMES[name] if first else ""
            first = False
            L.append(f"{nm} & {label} & {g['G']:.1f} & {g['T']:.1f} & {g['D']:.1f} & {gt['D']:.1f} & "
                     f"{g['DW']:.1f} & {gt['DW']:.1f} & {m40['G']:.1f} & {m64['G']:.1f}\\\\")
        L.append(r"\addlinespace")
    open(os.path.join(PAPER, "tables", "grover.tex"), "w").write("\n".join(L[:-1]) + "\n")

    # classification table numbers
    L = []
    for name in PROGRAMS:
        p = PROGRAMS[name]()
        r = res[name]
        saved = r["S0"]["width"] - r["S1"]["width"]
        L.append(f"{NAMES[name]} & {p.key_bits} & {sum(p.registers.values())} & "
                 f"{p.key_class} & {saved} & {BMAX[name]} & {fmt(ivvar[name]['min'])}--{fmt(ivvar[name]['max'])}\\\\")
    open(os.path.join(PAPER, "tables", "classes.tex"), "w").write("\n".join(L) + "\n")


def write_physical_table(phys):
    L = []
    lab = {"CKB": "CIB (measured)", "S0": "Reference", "P": "Embedded+KG", "W": "Min. width",
           "S7": "Garbage-free", "S8": "Min. $T$-depth"}
    for name, rows in phys.items():
        first = True
        for tag in ["CKB", "S0", "P", "W", "S7", "S8"]:
            if tag not in rows:
                continue
            a, b = rows[tag]["qubit_gate_ns_e3"], rows[tag]["qubit_gate_ns_e4"]
            nm = NAMES[name] if first else ""
            first = False
            L.append(f"{nm} & {lab[tag]} & {fmt(a['logical_qubits'])} & {a['code_distance']} & "
                     f"{a['physical_qubits'] / 1e6:.2f} & {a['iteration_runtime_ns'] / 1e9:.2f} & "
                     f"{a['search_log2_years']:.1f} & {b['code_distance']} & {b['physical_qubits'] / 1e6:.2f} & "
                     f"{b['search_log2_years']:.1f}\\\\")
        L.append(r"\addlinespace")
    open(os.path.join(PAPER, "tables", "physical.tex"), "w").write("\n".join(L[:-1]) + "\n")


def write_ablation_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for name in PROGRAMS:
        r = res[name]
        for ax, key in zip(axes, ("width", "t", "t_depth")):
            ax.plot(range(len(tags)), [r[t][key] / r["S0"][key] for t in tags], marker=MARKS[name],
                    ms=4, label=NAMES[name])
    for ax, ttl in zip(axes, ("width / width(S0)", "$T$-count / $T$-count(S0)", "$T$-depth / $T$-depth(S0)")):
        ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags)
        ax.set_yscale("log"); ax.set_title(ttl, fontsize=10); ax.grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figures", "ablation.pdf"), metadata=PDF_META)


def write_figures(res, trade):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, pts in trade.items():
        w = [p for p in pts if p["kind"] == "window"]
        r = [p for p in pts if p["kind"] == "retain"]
        ln, = axes[0].plot([p["width"] for p in w], [p["t_depth"] for p in w], "-", marker=MARKS[name],
                           ms=4, label=NAMES[name])
        axes[0].plot([p["width"] for p in r], [p["t_depth"] for p in r], "--", marker=MARKS[name],
                     ms=4, color=ln.get_color(), mfc="none")
        s0 = res[name]["S0"]
        axes[0].plot([s0["width"]], [s0["t_depth"]], marker="*", ms=11, color=ln.get_color(), ls="none")
        dw = [p["t_depth"] * p["width"] for p in pts]
        axes[1].plot([p["width"] for p in pts], [math.log2(x) for x in dw], ls="none",
                     marker=MARKS[name], ms=4, color=ln.get_color(), label=NAMES[name])
        axes[1].plot([s0["width"]], [math.log2(s0["t_depth"] * s0["width"])], marker="*", ms=11,
                     color=ln.get_color(), ls="none")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("active logical qubits $W$"); axes[0].set_ylabel("$T$-depth of one iteration")
    axes[0].set_title("solid: window sweep, dashed: retention sweep, star: S0", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("active logical qubits $W$"); axes[1].set_ylabel(r"$\log_2(T\text{-depth}\times W)$ per iteration")
    axes[1].set_title("star: reference S0", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "figures", "tradeoff.pdf"), metadata=PDF_META)
    print("figure written")


if __name__ == "__main__" and "--latency-only" in sys.argv:
    lat = run_latency()
    json.dump(lat, open(os.path.join(RES, "latency.json"), "w"), indent=1)
    write_latency_table(lat)
elif __name__ == "__main__" and "--comparison-only" in sys.argv:
    comp = run_comparison()
    json.dump(comp, open(os.path.join(RES, "comparison.json"), "w"), indent=1)
    write_comparison_table(comp)
elif __name__ == "__main__" and "--physical-only" in sys.argv:
    res = json.load(open(os.path.join(RES, "designs.json")))
    phys = run_physical(res)
    json.dump(phys, open(os.path.join(RES, "physical.json"), "w"), indent=1)
    write_physical_table(phys)
elif __name__ == "__main__" and "--tables-only" in sys.argv:
    res = json.load(open(os.path.join(RES, "designs.json")))
    write_tables(res, json.load(open(os.path.join(RES, "tradeoffs.json"))),
                 json.load(open(os.path.join(RES, "iv_variation.json"))))
    write_figures(res, json.load(open(os.path.join(RES, "tradeoffs.json"))))
    write_physical_table(json.load(open(os.path.join(RES, "physical.json"))))
    write_ablation_figure(res)
    write_comparison_table(json.load(open(os.path.join(RES, "comparison.json"))))
    write_latency_table(json.load(open(os.path.join(RES, "latency.json"))))
    from aer_grover import write_table as write_aer_table
    write_aer_table()
elif __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    res = run_designs()
    json.dump(res, open(os.path.join(RES, "designs.json"), "w"), indent=1)
    trade = run_tradeoffs()
    json.dump(trade, open(os.path.join(RES, "tradeoffs.json"), "w"), indent=1)
    ivvar = run_iv_variation(5 if "--fast" in sys.argv else 20)
    json.dump(ivvar, open(os.path.join(RES, "iv_variation.json"), "w"), indent=1)
    write_tables(res, trade, ivvar)
    write_figures(res, trade)
    phys = run_physical(res)
    json.dump(phys, open(os.path.join(RES, "physical.json"), "w"), indent=1)
    write_physical_table(phys)
    write_ablation_figure(res)
    comp = run_comparison()
    json.dump(comp, open(os.path.join(RES, "comparison.json"), "w"), indent=1)
    write_comparison_table(comp)
    costs = {name: {tag: {str(md): grover_cost(PROGRAMS[name]().key_bits, s, md)
                          for md in (None, 40, 64, 96)} for tag, s in res[name].items()}
             for name in PROGRAMS}
    json.dump(costs, open(os.path.join(RES, "grover_costs.json"), "w"), indent=1)
