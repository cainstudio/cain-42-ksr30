def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    known = {x.tobytes() for x in items}
    # pair products of items
    P = {}
    for a in items:
        for b in items:
            P[then(a, b).tobytes()] = 1
    inv_items = [inv(x) for x in items]
    cand = {}   # bytes -> set of target indices
    tot = {}
    for ti, t in enumerate(dev_targets):
        t = np.asarray(t, dtype=np.uint8)
        tb = t.tobytes()
        if tb in known or tb in P:
            continue
        found = set()
        for ei in inv_items:
            for m in (then(t, ei), then(ei, t)):
                mb = m.tobytes()
                if mb in known or mb not in P:
                    continue
                found.add(mb)
        for mb in found:
            cand.setdefault(mb, set()).add(ti)
            tot[mb] = tot.get(mb, 0) + 1
    out = []
    chosen = set()
    covered = set()
    keys = sorted(cand.keys())
    while len(out) < k and len(chosen) < len(keys):
        best = None
        bs = None
        for kb in keys:
            if kb in chosen:
                continue
            s = (len(cand[kb] - covered), tot[kb])
            if bs is None or s > bs:
                bs = s
                best = kb
        chosen.add(best)
        covered |= cand[best]
        out.append(best)
    # fallback: deeper candidates, original style
    if len(out) < k:
        ends = list(items)
        n = 0
        for a in prims:
            for b in prims:
                ends.append(then(a, b))
        counts = {}
        for t in dev_targets:
            for e in ends:
                ei = inv(e)
                for c in (then(t, ei), then(ei, t)):
                    kb = c.tobytes()
                    if kb in known or kb in chosen:
                        continue
                    counts[kb] = counts.get(kb, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for kb, _ in ranked:
            if len(out) >= k:
                break
            if kb not in chosen:
                chosen.add(kb)
                out.append(kb)
    if len(out) < k:
        for kb in sorted(P.keys()):
            if len(out) >= k:
                break
            if kb not in known and kb not in chosen:
                chosen.add(kb)
                out.append(kb)
    return [np.frombuffer(kb, dtype=np.uint8).copy() for kb in out[:k]]
