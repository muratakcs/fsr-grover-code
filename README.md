# fsr-grover-code

Authors: Murat Ak (Akdeniz University), Turgut Hanoymak (Van Yüzüncü Yıl University)

## Grover oracles for FSR-based stream ciphers

Code, data and verification suite for the paper *Grover Oracles for
Feedback-Shift-Register Stream Ciphers: Key Liveness, Parallel AND Windows and
Logical-to-Physical Resource Estimates* (M. Ak, T. Hanoymak). Run all commands
from this folder. Tables and figures are written to `output/`.

Ciphers: Trivium, Kreyvium, Grain v1, Grain-128, Grain-128AEADv2 (NIST LWC finalist),
plus the 2019 (round-2) Grain-128AEAD for the comparison with Anand et al.

## Layout

```
qfsr/ciphers.py      independent classical reference implementations
qfsr/programs.py     ciphers as in-place FSR programs (per-clock update jobs)
qfsr/compiler.py     program -> one Grover iteration (F, marker, F^-1, diffusion)
qfsr/circuit.py      logical gates, Clifford+T lowering, metrics (T-depth model)
qfsr/kg.py           Qiskit Khattar–Gidney MCX lowering (narrow marker and diffusion)
qfsr/sim.py          classical simulator with uncompute assertions; sparse state-vector simulator
baselines/ckb.py     measured reconstruction of the Chakraborty-Islam-Baksi Trivium oracle (their public code, run verbatim)
qfsr/qiskit_export.py export to qiskit.QuantumCircuit / OpenQASM 3 and Qiskit-based metrics
qiskit_check.py      recomputes every reported count with Qiskit's own functions; writes results/qasm/*.qasm.gz
aer_grover.py        end-to-end Grover key search on full-round ciphers in Qiskit Aer (MPS)
experiments.py       all experiments (incl. surface-code estimates via qsharp.estimator) -> results/*.json, output/tables/*.tex, output/figures/*.pdf
tests/test_vectors.py    classical models vs third-party reference code (tests/testvectors.json)
tests/test_window.py     Proposition 3: analytic window is tight; forced hoisting is correct at B* and fails at B*+1
tests/test_dead.py       Proposition 2 (output liveness): dead feedback writes match the closed form
tests/test_inverse.py    Propositions 3-4: no same-clock nonlinear read-after-write; longest restoration path vs. inverse T-depth
depth_models.py          full depth with conditional CZ as one layer (reported) vs. expanded into H, CX, H
tests/test_circuits.py   gadgets, diffusion, KG blocks, classical + full-size coherent oracle checks
tests/external/gen_vectors.py  re-downloads the third-party sources and regenerates testvectors.json
results/             raw results (JSON) and test logs of the run reported in the paper
```

## Reproduce

```
pip install -r requirements.txt   # or requirements-lock.txt for the exact versions used in the paper
python experiments.py                 # ~3 minutes; regenerates every table and figure
python experiments.py --physical-only # surface-code estimates only
python baselines/ckb.py               # rebuild + measure the published Trivium oracle
python experiments.py --comparison-only  # oracle comparison with Chakraborty et al. and Anand et al.
python qiskit_check.py --qasm --roundtrip  # Qiskit cross-check of all 72 circuits + OpenQASM 3 export (~3 min, round trip ~5 min)
python aer_grover.py trivium Wa 3 2        # Grover on full Trivium, 3 unknown key bits, 2 seeds (~5 min per seed)
python aer_grover.py --table               # LaTeX table of all Aer runs
python aer_grover.py --unique              # classical check: exactly one of the 2^r candidates matches z* in every run
python experiments.py --latency-only     # full depth vs. measurement feed-forward latency L = 1, 10, 100
python tests/test_circuits.py grain128aead_r2  # verify the 2019 Grain-128AEAD used for that comparison
python experiments.py --tables-only   # rebuild every table and figure from results/*.json (seconds)
python tests/test_vectors.py
python tests/test_dead.py
python tests/test_inverse.py          # assumption of Prop. 3; restoration paths of Prop. 4 (~2 min)
python tests/test_window.py           # Prop. 3: structural window is tight; forced hoisting fails at B*+1 (~5 min)
python depth_models.py                # sensitivity of full depth to the conditional-gate convention (~3 min)
python tests/test_circuits.py trivium kreyvium        # ~1 minute per cipher group
python tests/test_circuits.py grainv1 grain128 grain128aead
python tests/test_circuits.py         # everything, including gadget/diffusion/KG checks
python tests/test_circuits.py --quick # coherent check of design S6 only
```

`tests/external/gen_vectors.py` needs `node`, `g++`, `gcc` and network access
to GitHub (it fetches fzxx/Trivium-Grain, renaud1239/Kreyvium, SuisChan/grain128,
rweather/lwc-finalists (Grain-128AEADv2, checked against the official KAT) and
sumanta1009/Trivium_Grover). The third-party sources are not
redistributed here.

## Designs (experiments.designs)

| Tag | Description |
|-----|-------------|
| S0 | separate key register, 7-T Toffoli updates, public constants in wires, exact-Toffoli tree marker/diffusion |
| S1 | + key embedding (load-only ciphers) |
| S2 | + public-constant folding |
| S3 | + dead-update elimination (output liveness, qfsr.programs.dead_writes) |
| S4 | + logical-AND updates with measurement-based uncomputation, AND-tree marker/diffusion |
| S5 | + product sharing |
| S6 | + hoisting window B* (82, 82, 16, 33, 33) |
| S7 | + T-depth-1 AND gadget ("garbage-free") |
| S8 | + all AND results retained until F^-1 ("min. T-depth") |
| CKB | "CIB" in the paper: measured reconstruction of the published Trivium oracle (baselines/ckb.py; cached in results/ckb_row.json) |
| P  | S1 with Khattar–Gidney marker/diffusion (key embedding with Toffoli updates) |
| Wa / Wb | narrow AND-based designs with KG marker (S5- and S4-based); W = narrower of the two ("min. width") |

## Metrics

Width = distinct wires touched. T-depth / depth: dependency model on the
emitted gate order (T gates weight 1 / all gates weight 1). A classically
controlled gate also depends on the measured wire that controls it; a
measurement plus feed-forward costs `meas_latency` layers (default 1). Classically
controlled CZ counted as H·CX·H and as always applied. All numbers refer to
one complete iteration from initialised inputs.

## Verification notes

The sparse simulator cannot run the Khattar–Gidney blocks at full size
(relative-phase Toffolis leave Hadamards open, giving exponentially many
branches); these blocks are checked exhaustively up to 10 controls and the
full-size oracle checks of designs Wa/Wb use the AND-tree marker (their
evaluators F, F^-1 do not depend on the marker).

## Third-party code

`baselines/ckb.py` downloads the notebook of Chakraborty, Islam and Baksi
(github.com/sumanta1009/Trivium_Grover) at run time and executes their functions
verbatim. That repository carries no licence, so its code is not included here.

## Citation

If you use this code, please cite the paper. Citation metadata is in `CITATION.cff`.

## Exported circuits

`results/qasm/<program>_<design>.qasm.gz` contains one complete Grover iteration
(F, marker, F^-1, diffusion) in OpenQASM 3 for designs S0, P (Embedded+KG),
Wa, Wb, S7 and S8 of every program. Measured uncomputations appear as
`m[i] = measure q[j];` followed by `if (m[i]) { ... }` blocks. Load with

```python
import gzip
from qiskit import qasm3            # needs: pip install qiskit-qasm3-import
qc = qasm3.loads(gzip.open("results/qasm/trivium_Wa.qasm.gz", "rt").read())
```

## License

MIT, see `LICENSE`.
