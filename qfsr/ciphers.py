"""Independent classical reference implementations (bit level).

Every function takes key and IV as lists of bits and returns the list of
keystream bits that a known-plaintext Grover adversary observes.  The bit
conventions are documented per cipher and were checked against third-party
reference code (see tests/test_vectors.py and tests/testvectors.json).
"""


def trivium(key, iv, nbits, init_clocks=1152):
    """Trivium (De Canniere-Preneel).  key[i] -> s_{i+1}, iv[i] -> s_{i+94}."""
    assert len(key) == 80 and len(iv) == 80
    s = [0] * 288
    s[0:80] = key
    s[93:173] = iv
    s[285] = s[286] = s[287] = 1
    out = []
    for t in range(init_clocks + nbits):
        t1 = s[65] ^ s[92]
        t2 = s[161] ^ s[176]
        t3 = s[242] ^ s[287]
        if t >= init_clocks:
            out.append(t1 ^ t2 ^ t3)
        t1 ^= (s[90] & s[91]) ^ s[170]
        t2 ^= (s[174] & s[175]) ^ s[263]
        t3 ^= (s[285] & s[286]) ^ s[68]
        s = [t3] + s[0:92] + [t1] + s[93:176] + [t2] + s[177:287]
    return out


def kreyvium(key, iv, nbits, init_clocks=1152):
    """Kreyvium (Canteaut et al., FSE 2016); conventions of the reference code
    of the designers: K*_t = key[t mod 128], IV*_t = iv[t mod 128]."""
    assert len(key) == 128 and len(iv) == 128
    s = [1] * 288
    s[0:93] = key[0:93]
    s[93:177] = iv[0:84]
    s[177:221] = iv[84:128]
    s[287] = 0
    out = []
    for t in range(init_clocks + nbits):
        kb, vb = key[t % 128], iv[t % 128]
        t1 = s[65] ^ s[92]
        t2 = s[161] ^ s[176]
        t3 = s[242] ^ s[287] ^ kb
        if t >= init_clocks:
            out.append(t1 ^ t2 ^ t3)
        t1 ^= (s[90] & s[91]) ^ s[170] ^ vb
        t2 ^= (s[174] & s[175]) ^ s[263]
        t3 ^= (s[285] & s[286]) ^ s[68]
        s = [t3] + s[0:92] + [t1] + s[93:176] + [t2] + s[177:287]
    return out


def _grainv1_step(b, s):
    z = (b[1] ^ b[2] ^ b[4] ^ b[10] ^ b[31] ^ b[43] ^ b[56])
    x0, x1, x2, x3, x4 = s[3], s[25], s[46], s[64], b[63]
    z ^= (x1 ^ x4 ^ (x0 & x3) ^ (x2 & x3) ^ (x3 & x4) ^ (x0 & x1 & x2) ^
          (x0 & x2 & x3) ^ (x0 & x2 & x4) ^ (x1 & x2 & x4) ^ (x2 & x3 & x4))
    nb = (s[0] ^ b[62] ^ b[60] ^ b[52] ^ b[45] ^ b[37] ^ b[33] ^ b[28] ^ b[21] ^
          b[14] ^ b[9] ^ b[0] ^ (b[63] & b[60]) ^ (b[37] & b[33]) ^ (b[15] & b[9]) ^
          (b[60] & b[52] & b[45]) ^ (b[33] & b[28] & b[21]) ^
          (b[63] & b[45] & b[28] & b[9]) ^ (b[60] & b[52] & b[37] & b[33]) ^
          (b[63] & b[60] & b[21] & b[15]) ^ (b[63] & b[60] & b[52] & b[45] & b[37]) ^
          (b[33] & b[28] & b[21] & b[15] & b[9]) ^
          (b[52] & b[45] & b[37] & b[33] & b[28] & b[21]))
    ns = s[0] ^ s[13] ^ s[23] ^ s[38] ^ s[51] ^ s[62]
    return z, nb, ns


def grain_v1(key, iv, nbits, init_clocks=160):
    """Grain v1 (Hell-Johansson-Meier).  key[i] -> b_i, iv[i] -> s_i."""
    assert len(key) == 80 and len(iv) == 64
    b = list(key)
    s = list(iv) + [1] * 16
    out = []
    for t in range(init_clocks + nbits):
        z, nb, ns = _grainv1_step(b, s)
        if t < init_clocks:
            nb ^= z
            ns ^= z
        else:
            out.append(z)
        b = b[1:] + [nb]
        s = s[1:] + [ns]
    return out


def _grain128_z(b, s, x8):
    h = ((b[12] & s[8]) ^ (s[13] & s[20]) ^ (b[95] & s[42]) ^ (s[60] & s[79]) ^
         (b[12] & b[95] & s[x8]))
    return h ^ s[93] ^ b[2] ^ b[15] ^ b[36] ^ b[45] ^ b[64] ^ b[73] ^ b[89]


def grain128(key, iv, nbits, init_clocks=256):
    """Grain-128 (Hell-Johansson-Maximov-Meier, ISIT 2006)."""
    assert len(key) == 128 and len(iv) == 96
    b = list(key)
    s = list(iv) + [1] * 32
    out = []
    for t in range(init_clocks + nbits):
        z = _grain128_z(b, s, 95)
        nb = (s[0] ^ b[0] ^ b[26] ^ b[56] ^ b[91] ^ b[96] ^ (b[3] & b[67]) ^
              (b[11] & b[13]) ^ (b[17] & b[18]) ^ (b[27] & b[59]) ^
              (b[40] & b[48]) ^ (b[61] & b[65]) ^ (b[68] & b[84]))
        ns = s[0] ^ s[7] ^ s[38] ^ s[70] ^ s[81] ^ s[96]
        if t < init_clocks:
            nb ^= z
            ns ^= z
        else:
            out.append(z)
        b = b[1:] + [nb]
        s = s[1:] + [ns]
    return out


def grain128aead_preoutput(key, iv, nclocks):
    """Pre-output bits y_0 .. y_{nclocks-1} of Grain-128AEADv2 (NIST LWC
    finalist).  Initialisation: 320 clocks with y fed back into both
    registers; 64 clocks with y and key bits fed back (NFSR: k_0..k_63,
    LFSR: k_64..k_127); 128 clocks that fill the authentication registers.
    Bits are LSB-first within bytes, as in the reference implementations."""
    assert len(key) == 128 and len(iv) == 96
    b = list(key)
    s = list(iv) + [1] * 31 + [0]
    ys = []
    for t in range(nclocks):
        y = _grain128_z(b, s, 94)
        nb = (b[0] ^ b[26] ^ b[56] ^ b[91] ^ b[96] ^ (b[3] & b[67]) ^ (b[11] & b[13]) ^
              (b[17] & b[18]) ^ (b[27] & b[59]) ^ (b[40] & b[48]) ^ (b[61] & b[65]) ^
              (b[68] & b[84]) ^ (b[22] & b[24] & b[25]) ^ (b[70] & b[78] & b[82]) ^
              (b[88] & b[92] & b[93] & b[95]))
        ns = s[0] ^ s[7] ^ s[38] ^ s[70] ^ s[81] ^ s[96]
        if t < 320:
            ns ^= y
            nb ^= y
        elif t < 384:
            ns ^= y ^ key[64 + t - 320]
            nb ^= y ^ key[t - 320]
        nb ^= s[0]
        ys.append(y)
        b = b[1:] + [nb]
        s = s[1:] + [ns]
    return ys


GRAIN128AEAD_MSG_START = 528  # 512 initialisation clocks + 16 clocks for the encoded |AD| = 0


def grain128aead(key, iv, nbits):
    """Encryption keystream bits for an empty associated-data string:
    z_i = y_{528 + 2 i}."""
    ys = grain128aead_preoutput(key, iv, GRAIN128AEAD_MSG_START + 2 * nbits)
    return [ys[GRAIN128AEAD_MSG_START + 2 * i] for i in range(nbits)]


def grain128aead_r2_preoutput(key, iv, nclocks):
    """Pre-output bits of the 2019 (NIST LWC round 2) Grain-128AEAD, studied by
    Anand et al.: 256 clocks with output feedback, then 128 clocks in which
    k_{t-256} is added to the LFSR feedback; official reference semantics."""
    assert len(key) == 128 and len(iv) == 96
    b = list(key)
    s = list(iv) + [1] * 31 + [0]
    ys = []
    for t in range(nclocks):
        y = _grain128_z(b, s, 94)
        nb = (b[0] ^ b[26] ^ b[56] ^ b[91] ^ b[96] ^ (b[3] & b[67]) ^ (b[11] & b[13]) ^
              (b[17] & b[18]) ^ (b[27] & b[59]) ^ (b[40] & b[48]) ^ (b[61] & b[65]) ^
              (b[68] & b[84]) ^ (b[22] & b[24] & b[25]) ^ (b[70] & b[78] & b[82]) ^
              (b[88] & b[92] & b[93] & b[95]))
        ns = s[0] ^ s[7] ^ s[38] ^ s[70] ^ s[81] ^ s[96]
        if t < 256:
            ns ^= y
            nb ^= y
        elif t < 384:
            ns ^= key[t - 256]
        nb ^= s[0]
        ys.append(y)
        b = b[1:] + [nb]
        s = s[1:] + [ns]
    return ys


def grain128aead_r2(key, iv, nbits):
    """Setting of Anand et al.: z_i = y_{384+2i}."""
    ys = grain128aead_r2_preoutput(key, iv, 384 + 2 * nbits)
    return [ys[384 + 2 * i] for i in range(nbits)]


def grain128aead_r2_ad0(key, iv, nbits):
    """Encryption keystream with empty AD (z_i = y_{400+2i}); used only to check
    the model against the official 2019 reference implementation."""
    ys = grain128aead_r2_preoutput(key, iv, 400 + 2 * nbits)
    return [ys[400 + 2 * i] for i in range(nbits)]


CIPHERS = {
    "trivium": dict(fn=trivium, key=80, iv=80),
    "kreyvium": dict(fn=kreyvium, key=128, iv=128),
    "grainv1": dict(fn=grain_v1, key=80, iv=64),
    "grain128": dict(fn=grain128, key=128, iv=96),
    "grain128aead": dict(fn=grain128aead, key=128, iv=96),
    "grain128aead_r2": dict(fn=grain128aead_r2, key=128, iv=96),
    "grain128aead_r2_ad0": dict(fn=grain128aead_r2_ad0, key=128, iv=96),
}


def keystream(name, key, iv, nbits):
    return CIPHERS[name]["fn"](key, iv, nbits)
