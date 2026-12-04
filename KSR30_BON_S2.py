def mine(dev_targets, prims, lib, k):
    items = list(prims) + list(lib)
    known = {x.tobytes() for x in items}
    prods = set()
    for x in items:
        for y in items:
            prods.add(then(x, y).tobytes())
    solved = known | prods
    invs = [inv(c) for c in items]
    counts = {}
    loose = {}
    for t in dev_targets:
        tb = t.tobytes()
        if tb in solved:
            continue
        seen = set()
        for ci in invs:
            for m in (then(t, ci), then(ci, t)):
                kb = m.tobytes()
                if kb in known or kb in seen:
                    continue
                seen.add(kb)
                if kb in prods:
                    counts[kb] = counts.get(kb, 0) + 1
                else:
                    loose[kb] = loose.get(kb, 0) + 1
    out = []
    used = set()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for kb, _ in ranked:
        if len(out) >= k:
            break
        out.append(kb)
        used.add(kb)
    if len(out) < k:
        # fallback: products of items (intermediates likely built from items), then loose candidates
        ranked2 = sorted(((v, kb) for kb, v in loose.items() if v > 1), key=lambda p: (-p[0], p[1]))
        for v, kb in ranked2:
            if len(out) >= k:
                break
            if kb not in used:
                out.append(kb)
                used.add(kb)
    if len(out) < k:
        for a in prims:
            for b in prims:
                if len(out) >= k:
                    break
                kb = then(a, b).tobytes()
                if kb not in known and kb not in used:
                    out.append(kb)
                    used.add(kb)
    return [np.frombuffer(kb, dtype=np.uint8).copy() for kb in out[:k]]
