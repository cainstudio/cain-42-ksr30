def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    I = np.array(items, dtype=np.uint8)
    n = len(items)
    Inv = np.array([inv(x) for x in items], dtype=np.uint8)
    known = {x.tobytes() for x in items}
    # depth-2 closure set
    pairs = set()
    for a in items:
        B = I[:, a]  # B[j] = then(a, items[j])
        for r in B:
            pairs.add(r.tobytes())
    solved_set = known | pairs
    counts = {}
    for t in dev_targets:
        t = np.asarray(t, dtype=np.uint8)
        if t.tobytes() in solved_set:
            continue
        cands = set()
        X1 = Inv[:, t]       # then(t, inv(c)) = inv(c)[t]
        X2 = t[Inv]          # then(inv(a), t) = t[inv(a)]
        for X in (X1, X2):
            for r in X:
                kb = r.tobytes()
                if kb in pairs and kb not in known:
                    cands.add(kb)
        for kb in cands:
            counts[kb] = counts.get(kb, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    out = [np.frombuffer(kb, dtype=np.uint8).copy() for kb, _ in ranked[:k]]
    if len(out) < k:
        chosen = {o.tobytes() for o in out}
        ends = list(items)
        m = 0
        for a in prims:
            for b in prims:
                if m >= 48:
                    break
                ends.append(then(a, b))
                m += 1
        c2 = {}
        for t in dev_targets:
            t = np.asarray(t, dtype=np.uint8)
            for e in ends:
                ei = inv(e)
                for c in (then(t, ei), then(ei, t)):
                    kb = c.tobytes()
                    if kb in known or kb in chosen:
                        continue
                    c2[kb] = c2.get(kb, 0) + 1
        r2 = sorted(c2.items(), key=lambda kv: (-kv[1], kv[0]))
        for kb, _ in r2:
            if len(out) >= k:
                break
            out.append(np.frombuffer(kb, dtype=np.uint8).copy())
    return out[:k]
