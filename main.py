import os
import sys

BIT = [1 << i for i in range(40)]


def degen_order(n, adj, degs):
    """Vertex order for the colouring: reverse of the order in which
    vertices are removed when repeatedly deleting a maximum-degree
    vertex (degeneracy order of the complement graph, reversed).
    Bucket by degree; for dense graphs bucket by complement degree
    instead so each update loop runs over the sparser side."""
    rem = []
    alive = (1 << n) - 1
    if sum(degs) <= n * (n - 1) // 2:
        deg = degs[:]
        buckets = [0] * 40
        for v in range(n):
            buckets[deg[v]] |= BIT[v]
        cur = max(degs)
        for _ in range(n):
            while not buckets[cur]:
                cur -= 1
            b = buckets[cur] & -buckets[cur]
            v = b.bit_length() - 1
            buckets[cur] ^= b
            alive ^= b
            rem.append(v)
            nb = adj[v] & alive
            while nb:
                b2 = nb & -nb
                nb ^= b2
                u = b2.bit_length() - 1
                d = deg[u]
                buckets[d] ^= b2
                buckets[d - 1] |= b2
                deg[u] = d - 1
    else:
        # Complement degree; deleting a minimum-complement-degree
        # vertex is the same removal rule.
        full = alive
        deg = [n - 1 - degs[v] for v in range(n)]
        buckets = [0] * 40
        for v in range(n):
            buckets[deg[v]] |= BIT[v]
        cur = min(deg)
        for _ in range(n):
            while not buckets[cur]:
                cur += 1
            b = buckets[cur] & -buckets[cur]
            v = b.bit_length() - 1
            buckets[cur] ^= b
            alive ^= b
            rem.append(v)
            nb = full & ~adj[v] & alive
            while nb:
                b2 = nb & -nb
                nb ^= b2
                u = b2.bit_length() - 1
                d = deg[u]
                buckets[d] ^= b2
                buckets[d - 1] |= b2
                deg[u] = d - 1
                if d - 1 < cur:
                    cur = d - 1
    rem.reverse()
    return rem


def mis_layer_order(n, adj, degs):
    """Order by the layer in which a vertex is taken when repeatedly
    extracting a greedy independent set (a proper colouring of the
    graph); good for very sparse graphs."""
    deg_order = sorted(range(n), key=degs.__getitem__)
    remaining = (1 << n) - 1
    layer = [0] * n
    li = 0
    while remaining:
        m = remaining
        is_mask = 0
        for v in deg_order:
            if m >> v & 1:
                is_mask |= BIT[v]
                layer[v] = li
                m &= ~(BIT[v] | adj[v])
        remaining &= ~is_mask
        li += 1
    return sorted(range(n), key=lambda v: (layer[v], degs[v]))


def alpha_mcs(n, adj, degs, best):
    """Size of a maximum independent set, via max-clique branch and bound
    (Tomita MCS colouring bound) on the complement graph.  best is a
    lower bound already known."""
    full = (1 << n) - 1
    avg_deg = sum(degs) / n
    if avg_deg < 4:
        order = mis_layer_order(n, adj, degs)
    elif avg_deg <= 13 or avg_deg >= 30:
        order = degen_order(n, adj, degs)
    else:
        order = sorted(range(n), key=degs.__getitem__)
    # pb[v] is v's bit in the new labelling.
    pb = [0] * n
    for i, v in enumerate(order):
        pb[v] = BIT[i]
    # Complement adjacency in the new labelling, built by walking the
    # smaller of each vertex's neighbours / non-neighbours.
    cadj = [0] * n
    for i, v in enumerate(order):
        nb = adj[v]
        if degs[v] * 2 <= n:
            m = 0
            x = nb
            while x:
                b = x & -x
                x ^= b
                m |= pb[b.bit_length() - 1]
            cadj[i] = full & ~m & ~BIT[i]
        else:
            comp = full & ~nb & ~BIT[v]
            m = 0
            x = comp
            while x:
                b = x & -x
                x ^= b
                m |= pb[b.bit_length() - 1]
            cadj[i] = m
    ccadj = [cadj[v] | BIT[v] for v in range(n)]

    # Lower bound: greedy independent set, always taking a vertex of
    # minimum degree in the remaining graph (maximum complement degree
    # in the remaining candidate mask).
    greedy = 0
    mask = full
    while mask:
        bd = -1
        bv = 0
        x = mask
        while x:
            b = x & -x
            x ^= b
            d = (cadj[b.bit_length() - 1] & mask).bit_count()
            if d > bd:
                bd = d
                bv = b
        greedy += 1
        mask &= cadj[bv.bit_length() - 1]
    if greedy > best:
        best = greedy
    bestl = [best]

    bit = BIT

    def expand(mask, depth):
        # Greedy colouring of the complement; verts encodes colour<<6|v
        # in nondecreasing colour order.
        verts = []
        append = verts.append
        p = mask
        colour = 0
        while p:
            colour += 1
            avail = p
            base = colour << 6
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                append(base | v)
                p ^= b
                avail &= ~ccadj[v]
        m = mask
        for i in range(len(verts) - 1, -1, -1):
            e = verts[i]
            if depth + (e >> 6) <= bestl[0]:
                return
            v = e & 63
            new = m & cadj[v]
            if new:
                expand(new, depth + 1)
            elif depth + 1 > bestl[0]:
                bestl[0] = depth + 1
            m ^= bit[v]

    expand(full, 0)
    return bestl[0]


def sub_adj(adj, mask):
    """Induced subgraph on mask, relabelled to 0..k-1."""
    verts = []
    x = mask
    while x:
        b = x & -x
        x ^= b
        verts.append(b.bit_length() - 1)
    pos = {v: i for i, v in enumerate(verts)}
    sub = [0] * len(verts)
    for i, v in enumerate(verts):
        nb = adj[v] & mask
        m = 0
        while nb:
            b = nb & -nb
            nb ^= b
            m |= BIT[pos[b.bit_length() - 1]]
        sub[i] = m
    return len(verts), sub


def matching_size(n, adj, left, right):
    """Maximum bipartite matching (greedy pass, then Kuhn augmenting
    paths for the left vertices still unmatched), left to right."""
    nbrs = [None] * n
    left_verts = []
    x = left
    while x:
        b = x & -x
        x ^= b
        u = b.bit_length() - 1
        lst = []
        nb = adj[u] & right
        while nb:
            b2 = nb & -nb
            nb ^= b2
            lst.append(b2.bit_length() - 1)
        nbrs[u] = lst
        left_verts.append((len(lst), u))
    left_verts.sort()
    match_to = [-1] * n
    size = 0
    unmatched = []
    for _, u in left_verts:
        for v in nbrs[u]:
            if match_to[v] < 0:
                match_to[v] = u
                size += 1
                break
        else:
            unmatched.append(u)
    seen = [0] * n
    stamp = [0]

    def try_k(u):
        for v in nbrs[u]:
            if seen[v] == stamp[0]:
                continue
            seen[v] = stamp[0]
            if match_to[v] < 0 or try_k(match_to[v]):
                match_to[v] = u
                return True
        return False

    for u in unmatched:
        stamp[0] += 1
        if try_k(u):
            size += 1
    return size


def alpha_general(n, adj):
    """Maximum independent set size: split into connected components,
    solve bipartite components by Koenig's theorem (alpha = vertices
    minus maximum matching), the rest by alpha_core."""
    remaining = (1 << n) - 1
    total = 0
    while remaining:
        layer = remaining & -remaining
        comp = 0
        left = 0
        right = 0
        bip = True
        side = 0
        while layer:
            comp |= layer
            if side == 0:
                left |= layer
            else:
                right |= layer
            union = 0
            x = layer
            while x:
                b = x & -x
                x ^= b
                union |= adj[b.bit_length() - 1]
            if union & layer:
                bip = False
            layer = union & remaining & ~comp
            side ^= 1
        remaining &= ~comp
        k = comp.bit_count()
        if k == 1:
            total += 1
        elif bip:
            total += k - matching_size(n, adj, left, right)
        elif comp == (1 << n) - 1:
            total += alpha_core(n, adj)
        else:
            kk, sub = sub_adj(adj, comp)
            total += alpha_core(kk, sub)
    return total


def alpha_core(n, adj):
    """Alpha of a connected non-bipartite graph: leaf reduction, cheap
    bounds, then MCS search."""
    degs = [a.bit_count() for a in adj]
    if min(degs) <= 1:
        # Batch leaf reduction: every leaf can be taken into some
        # maximum independent set (a leaf-leaf edge is a K2 component
        # and contributes one, not two); isolated vertices are taken.
        taken = 0
        mask = (1 << n) - 1
        while mask:
            leaves = 0
            isolated = 0
            x = mask
            while x:
                b = x & -x
                x ^= b
                d = (adj[b.bit_length() - 1] & mask).bit_count()
                if d == 0:
                    isolated |= b
                elif d == 1:
                    leaves |= b
            if not leaves and not isolated:
                break
            if isolated:
                taken += isolated.bit_count()
                mask &= ~isolated
            if leaves:
                nbrs = 0
                x = leaves
                while x:
                    b = x & -x
                    x ^= b
                    nbrs |= adj[b.bit_length() - 1]
                nbrs &= mask
                k2 = leaves & nbrs
                taken += leaves.bit_count() - k2.bit_count() // 2
                mask &= ~(leaves | nbrs)
        if not mask:
            return taken
        if mask != (1 << n) - 1:
            k, sub = sub_adj(adj, mask)
            return taken + alpha_general(k, sub)
    # (Dense joins are already closed quickly by the colouring bound,
    # so no complement-component split is done.)
    # Cheap bounds first: a static greedy independent set (lower bound)
    # against a greedy clique cover (upper bound).  When they meet, the
    # answer is known without search (planted covers, circulant and
    # other clique-cover-tight graphs).
    order = sorted(range(n), key=degs.__getitem__)
    mask = (1 << n) - 1
    lb = 0
    for v in order:
        if mask >> v & 1:
            lb += 1
            mask &= ~(BIT[v] | adj[v])
    cover = 0
    mm = (1 << n) - 1
    while mm:
        cover += 1
        if cover > lb:
            break
        b = mm & -mm
        cand = mm & adj[b.bit_length() - 1]
        mm ^= b
        while cand:
            b2 = cand & -cand
            mm ^= b2
            cand &= adj[b2.bit_length() - 1]
    if cover <= lb:
        return lb
    return alpha_mcs(n, adj, degs, lb)


def solve_graph(n, adj):
    # Minimum vertex cover = vertices outside a maximum independent
    # set; isolated vertices count into the independent set, never
    # into the cover.
    if n == 0:
        return 0
    return n - alpha_general(n, adj)


def compute(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        for u, v in zip(nums[pos:end:2], nums[pos + 1:end:2]):
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        pos = end
        out.append(str(solve_graph(n, adj)))
    return ("\n".join(out) + "\n").encode()


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        with open(args[0], "rb") as f:
            data = f.read()
        res = compute(data)
        with open(args[1], "wb") as f:
            f.write(res)
        return
    for name in os.listdir("/input"):
        if name.endswith(".in"):
            with open("/input/" + name, "rb") as f:
                data = f.read()
            res = compute(data)
            with open("/output/" + name[:-3] + ".out", "wb") as f:
                f.write(res)
            return


if __name__ == "__main__":
    main()
