def mine(dev_targets, prims, lib, k):
    items = [np.asarray(x, dtype=np.uint8) for x in list(prims) + list(lib)]
    I = np.array(items, dtype=np.uint8)
    n = I.shape[0]
    rng = np.random.RandomState(12345)
    W = rng.randint(1, 2**62, size=32).astype(np.uint64)

    def hsh(a):
        return (a.astype(np.uint64) * W).sum(axis=-1)

    # all depth-2 products of items: P[b, a] = then(a, b)
    P = I[:, I].reshape(-1, 32)
    hp = hsh(P)
    hi = hsh(I)
    T = np.array([np.asarray(t, dtype=np.uint8) for t in dev_targets], dtype=np.uint8)
    ht = hsh(T)

    solved_set = set(hi.tolist()) | set(hp.tolist())
    w = np.array([0.05 if int(h) in solved_set else 1.0 for h in ht.tolist()])

    # unique candidates, keep original order, exclude known items
    _, first = np.unique(hp, return_index=True)
    first = np.sort(first)
    known = set(hi.tolist())
    keep = [i for i in first.tolist() if int(hp[i]) not in known]
    if not keep:
        return []
    cand = P[keep]
    p = cand.shape[0]

    th_sorted_idx = np.argsort(ht, kind="stable")
    ths = ht[th_sorted_idx]
    Tn = len(ths)
    cov = np.zeros((p, Tn), dtype=bool)

    def process(H, axes_m):
        idx = np.searchsorted(ths, H)
        idx = np.clip(idx, 0, Tn - 1)
        hit = ths[idx] == H
        nz = np.nonzero(hit)
        ms = nz[axes_m]
        tg = th_sorted_idx[idx[hit]]
        cov[ms, tg] = True

    if Tn > 0:
        A = I[:, cand]          # [c, m, x] = then(m, c)
        process(hsh(A), 1)
        B = cand[:, I]          # [m, c, x] = then(c, m)
        process(hsh(B), 0)

    score = cov.astype(np.float64) @ w
    order = np.argsort(-score, kind="stable")
    out = []
    for i in order[:k].tolist():
        out.append(cand[i].copy())
    return out
