def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    I = np.array(items, dtype=np.uint8)
    n = len(items)
    known = {x.tobytes() for x in items}
    # depth-2 closure: P[j,i] = then(I[i], I[j])
    P = I[:, I]
    S2 = set()
    for j in range(n):
        for i in range(n):
            S2.add(P[j, i].tobytes())
    INV = np.array([inv(x) for x in items], dtype=np.uint8)
    counts = {}
    unsolved = []
    for t in dev_targets:
        t = np.asarray(t, dtype=np.uint8)
        tb = t.tobytes()
        if tb in known or tb in S2:
            continue
        unsolved.append(t)
        seen = set()
        A = INV[:, t]      # then(t, inv(c))
        B = t[INV]         # then(inv(c), t)
        for arr in (A, B):
            for r in range(n):
                kb = arr[r].tobytes()
                if kb in known or kb in seen:
                    continue
                if kb in S2:
                    seen.add(kb)
        for kb in seen:
            counts[kb] = counts.get(kb, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    chosen = set()
    for kb, _ in ranked:
        if len(out) >= k:
            break
        out.append(np.frombuffer(kb, dtype=np.uint8).copy())
        chosen.add(kb)
    if len(out) < k:
        ends = list(items)
        c = 0
        for a in prims:
            for b in prims:
                if c >= 64:
                    break
                ends.append(then(a, b)); c += 1
        E = np.array(ends, dtype=np.uint8)
        EI = np.array([inv(x) for x in ends], dtype=np.uint8)
        cnt2 = {}
        for t in (unsolved if unsolved else [np.asarray(x, dtype=np.uint8) for x in dev_targets]):
            for arr in (EI[:, t], t[EI]):
                for r in range(arr.shape[0]):
                    kb = arr[r].tobytes()
                    if kb in known or kb in chosen:
                        continue
                    cnt2[kb] = cnt2.get(kb, 0) + 1
        r2 = sorted(cnt2.items(), key=lambda kv: (-kv[1], kv[0]))
        for kb, _ in r2:
            if len(out) >= k:
                break
            out.append(np.frombuffer(kb, dtype=np.uint8).copy())
    return out
