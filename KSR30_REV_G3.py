def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    n = len(items)
    I = np.array(items, dtype=np.uint8)
    known = {x.tobytes() for x in items}
    P = I[:, I]
    S2 = set()
    for j in range(n):
        for i in range(n):
            S2.add(P[j, i].tobytes())
    INV = np.array([inv(x) for x in items], dtype=np.uint8)

    ext = []
    c = 0
    for a in prims:
        for b in prims:
            if c >= 64:
                break
            ext.append(then(a, b))
            c += 1
    if ext:
        EI = np.array([inv(x) for x in ext], dtype=np.uint8)
    else:
        EI = None

    # cand -> {target index: value}
    cand = {}
    for ti, t in enumerate(dev_targets):
        t = np.asarray(t, dtype=np.uint8)
        tb = t.tobytes()
        solved = (tb in known) or (tb in S2)
        w = 0.4 if solved else 1.0
        contrib = {}
        for arr in (INV[:, t], t[INV]):
            for r in range(arr.shape[0]):
                kb = arr[r].tobytes()
                if kb in known:
                    continue
                if contrib.get(kb, 0) < w:
                    contrib[kb] = w
        if EI is not None:
            for arr in (EI[:, t], t[EI]):
                for r in range(arr.shape[0]):
                    kb = arr[r].tobytes()
                    if kb in known:
                        continue
                    v = 0.6 * w
                    if contrib.get(kb, 0) < v:
                        contrib[kb] = v
        for kb, v in contrib.items():
            d = cand.get(kb)
            if d is None:
                d = {}
                cand[kb] = d
            d[ti] = v

    bonus = {kb: (1.0 if kb in S2 else 0.0) for kb in cand}
    keys = sorted(cand.keys())
    tw = [1.0] * len(dev_targets)
    out = []
    chosen = set()
    while len(out) < k and len(chosen) < len(keys):
        best = None
        bs = -1.0
        for kb in keys:
            if kb in chosen:
                continue
            s = bonus[kb]
            for ti, v in cand[kb].items():
                s += v * tw[ti]
            if s > bs + 1e-12:
                bs = s
                best = kb
        if best is None:
            break
        chosen.add(best)
        out.append(np.frombuffer(best, dtype=np.uint8).copy())
        for ti, v in cand[best].items():
            if v >= 0.35:
                tw[ti] *= 0.5
    return out
