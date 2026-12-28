"""Regenerate tests/testvectors.json from third-party reference code.

Requires node, g++, gcc and network access to GitHub.  The downloaded
sources are:
  * fzxx/Trivium-Grain          (JavaScript Trivium and Grain v1)
  * renaud1239/Kreyvium         (designers' Kreyvium reference code, C++)
  * SuisChan/grain128           (Grain-128 test vectors, Rust)
  * Grain-128AEAD/Grain-128AEAD-sw-ref (official 2019 round-2 Grain-128AEAD, C)
  * rweather/lwc-finalists       (Grain-128AEADv2, NIST LWC finalist, C, with KATs)
  * sumanta1009/Trivium_Grover  (Chakraborty-Islam-Baksi code; used by baselines/ckb.py)
"""
import json, os, random, subprocess, urllib.request, zipfile, io

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "_src")
REPOS = ["fzxx/Trivium-Grain", "renaud1239/Kreyvium", "SuisChan/grain128",
         "rweather/lwc-finalists", "sumanta1009/Trivium_Grover",
         "Grain-128AEAD/Grain-128AEAD-sw-ref"]


def fetch():
    os.makedirs(WORK, exist_ok=True)
    for r in REPOS:
        d = os.path.join(WORK, r.replace("/", "_"))
        if os.path.isdir(d):
            continue
        data = urllib.request.urlopen(f"https://codeload.github.com/{r}/zip/HEAD").read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(d)


def find(pattern):
    for root, _, files in os.walk(WORK, followlinks=True):
        for f in files:
            p = os.path.join(root, f)
            if p.endswith(pattern):
                return p
    raise FileNotFoundError(pattern)


def rbits(n, rng):
    return [rng.randrange(2) for _ in range(n)]


def js_vectors(rng, n=4, nbits=256):
    js = find("TriviumGrain.js")
    out = {"trivium": [], "grainv1": []}
    cases = {"trivium": [([0]*80, [0]*80)] + [(rbits(80, rng), rbits(80, rng)) for _ in range(n)],
             "grainv1": [([0]*80, [0]*64)] + [(rbits(80, rng), rbits(64, rng)) for _ in range(n)]}
    script = f"""
const TG=require({json.dumps(js)});
const cases={json.dumps(cases)};
const res={{}};
for (const algo of ['trivium','grainv1']) {{
  res[algo]=[];
  for (const [k,v] of cases[algo]) {{
    const g = algo==='trivium'? TG.triviumKeystreamGen(Uint8Array.from(k),Uint8Array.from(v))
                              : TG.grainKeystreamGen(Uint8Array.from(k),Uint8Array.from(v));
    const bits=[];
    for (let i=0;i<{nbits//8};i++) {{
      const byte=g.next().value;
      for (let j=0;j<8;j++) bits.push(algo==='trivium'? (byte>>(7-j))&1 : (byte>>j)&1);
    }}
    res[algo].push({{key:k,iv:v,z:bits}});
  }}
}}
console.log(JSON.stringify(res));
"""
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def kreyvium_vectors(rng, n=4, nbits=46):
    src = find("kreyvium-ref.cpp")
    exe = os.path.join(WORK, "kreyvium_ref")
    code = open(src).read().replace("#define __VERBOSE__", "")
    tmp = os.path.join(WORK, "k.cpp")
    open(tmp, "w").write(code)
    subprocess.run(["g++", "-O2", "-o", exe, tmp], check=True)
    res = []
    for _ in range(n):
        k, v = rbits(128, rng), rbits(128, rng)
        r = subprocess.run([exe], input=" ".join(map(str, k + v)), capture_output=True, text=True, check=True)
        res.append({"key": k, "iv": v, "z": [int(x) for x in r.stdout.split()]})
    dat = open(find("kreyvium.dat")).read().split()
    outtxt = open(find("kreyvium.out")).read().split("\n")
    zline = [l for l in outtxt if l.strip() and not l.startswith(("key", "iv", "s ="))][-1]
    res.append({"key": [int(x) for x in dat[:128]], "iv": [int(x) for x in dat[128:256]],
                "z": [int(x) for x in zline.split()], "source": "kreyvium.out shipped by the designers"})
    return res


def grain128_vectors():
    # Test vectors embedded in SuisChan/grain128 (eSTREAM byte convention, LSB first).
    tv = [("00000000000000000000000000000000", "000000000000000000000000", "f09b7bf7d7f6b5c2de2ffc73ac21397f"),
          ("0123456789abcdef123456789abcdef0", "0123456789abcdef12345678", "afb5babfa8de896b4b9c6acaf7c4fbfd")]
    lib = open(find("grain128-HEAD/src/lib.rs")).read()
    res = []
    for k, v, z in tv:
        assert z in lib, "test vector not found in downloaded source"
        lsb = lambda h: [(b >> j) & 1 for b in bytes.fromhex(h) for j in range(8)]
        res.append({"key": lsb(k), "iv": lsb(v), "z": lsb(z)})
    return res


def grain128aead_vectors(rng, n=4, nbytes=18):
    """Grain-128AEADv2 keystream for an all-zero plaintext and empty AD, from
    the lwc-finalists implementation; the official KAT entry Count = 1 is
    checked first."""
    src = os.path.dirname(find("src/combined/grain-aead.c"))
    drv = os.path.join(WORK, "drv2.c")
    open(drv, "w").write(r'''
#include <stdio.h>
#include "grain-aead.h"
int main(void){ unsigned char k[16],n[12],m[64]={0},c[128]; size_t cl; int L; unsigned x;
 for(int i=0;i<16;i++){if(scanf("%x",&x)!=1)return 1;k[i]=x;}
 for(int i=0;i<12;i++){if(scanf("%x",&x)!=1)return 1;n[i]=x;}
 if(scanf("%d",&L)!=1)return 1;
 grain128_aead_encrypt(c,&cl,m,L,0,0,n,k);
 for(size_t i=0;i<cl;i++) printf("%02x",c[i]); return 0;}
''')
    exe = os.path.join(WORK, "g128aeadv2")
    subprocess.run(["gcc", "-O2", "-I", src, "-o", exe, drv, os.path.join(src, "grain-aead.c"),
                    os.path.join(src, "internal-grain128.c"), os.path.join(src, "internal-util.c")], check=True)
    run = lambda kb, nb, L: bytes.fromhex(subprocess.run([exe], input=" ".join(f"{x:02x}" for x in kb + nb) + f" {L}",
                                                          capture_output=True, text=True, check=True).stdout.strip())
    kat = run(bytes(range(16)), bytes(range(12)), 0).hex().upper()
    assert kat == "D51FD5D16177B434", kat          # test/kat/Grain-128AEAD.txt, Count = 1
    res = []
    lsb = lambda bs: [(b >> j) & 1 for b in bs for j in range(8)]
    for _ in range(n):
        kb, nb = bytes(rng.randrange(256) for _ in range(16)), bytes(rng.randrange(256) for _ in range(12))
        ct = run(kb, nb, nbytes)[:nbytes]         # zero plaintext -> ciphertext = keystream
        res.append({"key": lsb(kb), "iv": lsb(nb), "z": lsb(ct)})
    return res


def grain128aead_r2_vectors(rng, n=4, nbytes=18):
    """2019 Grain-128AEAD (round 2, studied by Anand et al.): keystream for an
    all-zero plaintext and empty AD from the official reference code."""
    ref = os.path.dirname(find("NIST/ref/grain128aead.c"))
    drv = os.path.join(WORK, "drv_r2.c")
    open(drv, "w").write('''
#include <stdio.h>
#include "crypto_aead.h"
int main(void){ unsigned char k[16],n[12],m[64]={0},c[128]; unsigned long long cl; int L; unsigned x;
 for(int i=0;i<16;i++){if(scanf("%x",&x)!=1)return 1;k[i]=x;}
 for(int i=0;i<12;i++){if(scanf("%x",&x)!=1)return 1;n[i]=x;}
 if(scanf("%d",&L)!=1)return 1;
 crypto_aead_encrypt(c,&cl,m,L,0,0,0,n,k);
 for(unsigned long long i=0;i<cl;i++) printf("%02x",c[i]); return 0;}
''')
    exe = os.path.join(WORK, "g128aead_r2")
    subprocess.run(["gcc", "-O2", "-I", ref, "-o", exe, drv, os.path.join(ref, "grain128aead.c")], check=True)
    lsb = lambda bs: [(b >> j) & 1 for b in bs for j in range(8)]
    res = []
    for _ in range(n):
        kb, nb = bytes(rng.randrange(256) for _ in range(16)), bytes(rng.randrange(256) for _ in range(12))
        r = subprocess.run([exe], input=" ".join(f"{x:02x}" for x in kb + nb) + f" {nbytes}",
                           capture_output=True, text=True, check=True)
        res.append({"key": lsb(kb), "iv": lsb(nb), "z": lsb(bytes.fromhex(r.stdout.strip())[:nbytes])})
    return res


if __name__ == "__main__":
    rng = random.Random(20261201)
    fetch()
    tv = js_vectors(rng)
    tv["kreyvium"] = kreyvium_vectors(rng)
    tv["grain128"] = grain128_vectors()
    tv["grain128aead"] = grain128aead_vectors(rng)
    tv["grain128aead_r2_ad0"] = grain128aead_r2_vectors(rng)
    json.dump(tv, open(os.path.join(HERE, "..", "testvectors.json"), "w"))
    print({k: len(v) for k, v in tv.items()})
