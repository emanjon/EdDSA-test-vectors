#!/usr/bin/env python3
"""Corner-case ML-DSA verification vectors built with the "zero public key" trick.

With t1 = 0 the verifier computes w' = A*z, which does not depend on the
challenge, so anyone can build a signature (c~, z, h) that verifies for any
chosen z and h.  That lets us place z coefficients and hints exactly where we
want them and so exercise every branch of FIPS 204 Algorithm 8.

Output: corner.json in Wycheproof mldsa_*_verify_test.json format, plus
corner.txt (one vector per line: param tcId expected pk msg ctx sig, hex,
"-" for empty) and corner_meta.json.  With --full the names are corner_full.*
and the norm bound is tested at every coefficient of z (9,814 vectors).

Needs: pip install numpy dilithium-py
"""
import hashlib, json, sys
import numpy as np
from dilithium_py.ml_dsa import ML_DSA_44, ML_DSA_65, ML_DSA_87

Q = 8380417
P = {
    "44": dict(D=ML_DSA_44, k=4, l=4, g1=1 << 17, g2=(Q - 1) // 88, beta=78, omega=80, cb=32),
    "65": dict(D=ML_DSA_65, k=6, l=5, g1=1 << 19, g2=(Q - 1) // 32, beta=196, omega=55, cb=48),
    "87": dict(D=ML_DSA_87, k=8, l=7, g1=1 << 19, g2=(Q - 1) // 32, beta=120, omega=75, cb=64),
}
FULL = "--full" in sys.argv          # exhaustive norm sweep (large)

def shake(*parts, n=64):
    x = hashlib.shake_256()
    for p in parts: x.update(p)
    return x.digest(n)

def pack(vals, bits):
    """Little-endian bit packing of non-negative integers, `bits` bits each."""
    v = np.asarray(vals, dtype=np.int64).reshape(-1)
    b = ((v[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(b, bitorder="little").tobytes()

def decompose(r, g2):
    rp = np.mod(r, Q)
    r0 = np.mod(rp, 2 * g2)
    r0 = np.where(r0 > g2, r0 - 2 * g2, r0)
    special = (rp - r0) == Q - 1
    r1 = np.where(special, 0, (rp - r0) // (2 * g2))
    r0 = np.where(special, r0 - 1, r0)
    return r1, r0

def use_hint(h, r, g2):
    m = (Q - 1) // (2 * g2)
    r1, r0 = decompose(r, g2)
    return np.where(h == 1, np.where(r0 > 0, (r1 + 1) % m, (r1 - 1) % m), r1)

def hint_pack(h, omega):
    k = h.shape[0]; y = bytearray(omega + k); idx = 0
    for i in range(k):
        for j in np.nonzero(h[i])[0]:
            y[idx] = int(j); idx += 1
        y[omega + i] = idx
    assert idx <= omega
    return bytes(y)

def negacyclic(a, b):
    c = np.convolve(a, b)
    r = c[:256].copy(); r[:255] -= c[256:]
    return np.mod(r, Q)

def shift(a, n):
    """a * X^n in Z_q[X]/(X^256+1); a has shape (k, 256)."""
    r = np.roll(a, n, axis=1)
    r[:, :n] = -r[:, :n]
    return np.mod(r, Q)

out = []; meta = {}
for pname, pr in P.items():
    D, k, l, g1, g2, beta, omega, cb = (pr[x] for x in ("D", "k", "l", "g1", "g2", "beta", "omega", "cb"))
    m = (Q - 1) // (2 * g2); w1bits = (m - 1).bit_length(); zbits = (2 * g1 - 1).bit_length(); B = g1 - beta
    rho = bytes(range(32)); pk = rho + bytes(320 * k); tr = shake(pk)
    Ahat = D._expand_matrix_from_seed(rho)
    A = np.array([[Ahat[i, j].from_ntt().coeffs for j in range(l)] for i in range(k)], dtype=np.int64)  # (k,l,256)
    rng = np.random.default_rng(int(pname))
    tc = [0]
    def mu_of(msg, ctx=b""): return shake(tr, bytes([0, len(ctx)]), ctx, msg)
    def w_of(z): return np.array([np.mod(sum(negacyclic(A[i, j], z[j]) for j in range(l)), Q) for i in range(k)], dtype=np.int64)
    def sig_of(z, h, w1, mu): return shake(mu, pack(w1, w1bits), n=cb) + pack(g1 - z, zbits) + hint_pack(h, omega)
    def add(res, flag, comment, sig, msg, ctx=b""):
        tc[0] += 1; hx = lambda b: b.hex() if b else "-"
        out.append(" ".join([pname, str(tc[0]), res, pk.hex(), hx(msg), hx(ctx), sig.hex()]))
        meta[f"{pname}:{tc[0]}"] = dict(result=res, flags=[flag], comment=comment)
    MSG = b"ML-DSA corner case test"; MU = mu_of(MSG)
    H0 = np.zeros((k, 256), dtype=np.int64)
    z0 = rng.integers(-(B - 1), B, size=(l, 256), dtype=np.int64); z0[0, 0] = 0
    w0 = w_of(z0)

    # ---- controls
    add("valid", "Control", "zero public key, random z, no hints", sig_of(z0, H0, use_hint(H0, w0, g2), MU), MSG)
    for t in range(3):
        h = np.zeros((k, 256), dtype=np.int64); n = int(rng.integers(1, omega + 1))
        h.reshape(-1)[rng.choice(k * 256, size=n, replace=False)] = 1
        add("valid", "Control", f"zero public key, random z, {n} random hints", sig_of(z0, h, use_hint(h, w0, g2), MU), MSG)

    # ---- A. infinity-norm bound on z at every coefficient
    edge = sorted(set(list(range(0, 17)) + [31, 32, 63, 64, 127, 128] + list(range(239, 256))))
    for j in range(l):
        for n in range(256):
            col = shift(A[:, j, :], n)
            for s in (1, -1):
                def variant(val):
                    z = z0.copy(); z[j, n] = val
                    w = np.mod(w0 + (val - z0[j, n]) * col, Q)
                    return sig_of(z, H0, use_hint(H0, w, g2), MU)
                if FULL or n in edge:
                    add("invalid", "NormBound", f"z[{j}][{n}] = {'+' if s > 0 else '-'}(gamma1 - beta), exactly on the bound", variant(s * B), MSG)
                if n in edge:
                    add("valid", "NormMax", f"z[{j}][{n}] = {'+' if s > 0 else '-'}(gamma1 - beta - 1), largest allowed", variant(s * (B - 1)), MSG)
    for (j, n) in ((0, 0), (l - 1, 255)):
        col = shift(A[:, j, :], n)
        for val, name in ((g1, "gamma1 (encoded as all-zero bits)"), (-g1 + 1, "-gamma1+1 (encoded as all-one bits)")):
            z = z0.copy(); z[j, n] = val; w = np.mod(w0 + (val - z0[j, n]) * col, Q)
            add("invalid", "NormBound", f"z[{j}][{n}] = {name}", sig_of(z, H0, use_hint(H0, w, g2), MU), MSG)

    # ---- B. UseHint / Decompose at exact coefficient values
    targets = [(0, "r = 0"), (1, "r = 1"), (Q - 1, "r = q-1 (decompose special case, r0 = -1)"),
               (Q - g2, "r = q-gamma2 (lowest value of the decompose special case)"),
               (Q - g2 - 1, "r = q-gamma2-1 (r1 = m-1, r0 = gamma2)"),
               (g2, "r = gamma2 (r1 = 0, r0 = gamma2)"), (g2 + 1, "r = gamma2+1 (r1 = 1, r0 = -gamma2+1)"),
               (2 * g2, "r = 2*gamma2 (r1 = 1, r0 = 0)"), (2 * g2 + 1, "r = 2*gamma2+1 (r0 = 1)"),
               (2 * g2 - 1, "r = 2*gamma2-1 (r0 = -1)"), ((m - 1) * 2 * g2, "r = (m-1)*2*gamma2 (r1 = m-1, r0 = 0)"),
               ((m // 2) * 2 * g2, "r = (m/2)*2*gamma2 (r0 = 0, r1 in mid range)")]
    col0 = A[:, 0, :]                                   # effect of changing z[0][0]
    for v, name in targets:
        found = None
        for i in range(k):
            for t in range(256):
                a = int(col0[i, t])
                if a == 0: continue
                d = (v - int(w0[i, t])) * pow(a, -1, Q) % Q
                if d > Q // 2: d -= Q
                if abs(d) <= B - 1: found = (i, t, d); break
            if found: break
        assert found, (pname, name)
        i, t, d = found
        z = z0.copy(); z[0, 0] = d; w = np.mod(w0 + d * col0, Q); assert int(w[i, t]) == v
        h1 = H0.copy(); h1[i, t] = 1
        good = use_hint(h1, w, g2); plain = use_hint(H0, w, g2)
        add("valid", "UseHintEdge", f"hint set on a coefficient with {name}", sig_of(z, h1, good, MU), MSG)
        add("valid", "DecomposeEdge", f"no hint, a coefficient has {name}", sig_of(z, H0, plain, MU), MSG)
        seen = {int(good[i, t])}
        for alt, why in (((int(good[i, t]) + 2) % m, "hint applied in the wrong direction"), (int(plain[i, t]), "hint ignored"),
                         ((int(good[i, t]) + 1) % m, "result off by one"), ((int(good[i, t]) - 1) % m, "result off by one")):
            if alt in seen: continue
            seen.add(alt); bad = good.copy(); bad[i, t] = alt
            add("invalid", "UseHintWrong", f"hint set on a coefficient with {name}; challenge computed with {why}", sig_of(z, h1, bad, MU), MSG)

    # ---- C. hint placement
    def hv(positions):
        h = H0.copy()
        for (i, t) in positions: h[i, t] = 1
        return h
    pats = [("single hint at index 0 of the first polynomial", [(0, 0)]),
            ("single hint at index 255 of the last polynomial", [(k - 1, 255)]),
            ("hints at index 0 and 255 of every polynomial", [(i, t) for i in range(k) for t in (0, 255)]),
            (f"exactly omega hints spread over all polynomials", [(x % k, (x * 37) % 256) for x in range(omega)])]
    for i in range(k):
        pats.append((f"omega hints, all in polynomial {i}, lowest indices", [(i, t) for t in range(omega)]))
        pats.append((f"omega hints, all in polynomial {i}, highest indices", [(i, 255 - t) for t in range(omega)]))
        pats.append((f"omega-1 hints in polynomial {i}", [(i, 2 * t) for t in range(omega - 1)]))
    for name, pos in pats:
        h = hv(pos); assert int(h.sum()) <= omega
        add("valid", "HintPlacement", name, sig_of(z0, h, use_hint(h, w0, g2), MU), MSG)

    # ---- D. message and context lengths around SHAKE block boundaries
    base = sig_of  # alias
    for n in (0, 1, 69, 70, 71, 72, 205, 206, 207, 341, 342, 343, 100000):
        msg = bytes((x * 7 + 1) & 255 for x in range(n))
        add("valid", "MessageLength", f"{n}-byte message", sig_of(z0, H0, use_hint(H0, w0, g2), mu_of(msg)), msg)
    for n in (1, 2, 66, 67, 68, 69, 70, 127, 128, 254, 255):
        ctx = bytes((x * 5 + 3) & 255 for x in range(n)); msg = b"abc"
        add("valid", "ContextLength", f"{n}-byte context", sig_of(z0, H0, use_hint(H0, w0, g2), mu_of(msg, ctx)), msg, ctx)

name = "corner_full" if FULL else "corner"
open(name + ".txt", "w").write("\n".join(out) + "\n"); json.dump(meta, open(name + "_meta.json", "w"))
groups = {}
for line in out:
    p_, tc_, res_, pk_, m_, ctx_, sig_ = line.split(); mm = meta[f"{p_}:{tc_}"]; hh = lambda x: "" if x == "-" else x
    g = groups.setdefault(p_, {"algorithm": f"ML-DSA-{p_}", "publicKey": pk_, "tests": []})
    g["tests"].append({"tcId": int(tc_), "comment": mm["comment"], "flags": mm["flags"], "msg": hh(m_), "ctx": hh(ctx_), "sig": sig_, "result": res_})
json.dump({"numberOfTests": len(out), "testGroups": list(groups.values())}, open(name + ".json", "w"))
import collections
print(len(out), dict(collections.Counter((m_["flags"][0], m_["result"]) for m_ in meta.values())))
