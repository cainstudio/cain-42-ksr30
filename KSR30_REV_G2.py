def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    n = len(items)
    I = np.array(items, dtype=np.uint8)
    known = {x.tobytes() for x in items}
    # depth-2 closure of the current library
    P = I[:, I]
    S2 = set()
    for j in range(n):
        for i in range(n):
            S2.add(P[j, i].tobytes())
    INV = np.array([inv(x) for x in items], dtype=np.uint8)

    # extended ends: items plus products of primitives
    ext = []
    c = 0
    for a in prims:
        for b in prims:
            if c >= 64:
                break
            ext.append(then(a, b))
            c += 1
    if ext:
        E = np.array(ext, dtype=np.uint8)
        EI = np.array([inv(x) for x in ext], dtype=np.uint8)
    else:
        E = EI = None

    score = {}
    for t in dev_targets:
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
            score[kb] = score.get(kb, 0.0) + v

    for kb in list(score.keys()):
        if kb in S2:
            score[kb] += 1.0

    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for kb, _ in ranked[:k]:
        out.append(np.frombuffer(kb, dtype=np.uint8).copy())
    return out
