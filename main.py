import os
import sys


def solve_component(n, adj):
    """Exact minimum vertex cover of the (small) graph given by bitmask adjacency."""
    best = [n]
    memo = {}

    def reduce_all(rem, cnt):
        # forced reductions: isolated vertices leave, degree-1 takes its neighbour
        while rem:
            x = rem
            applied = False
            while x:
                b = x & -x
                nb = adj[b.bit_length() - 1] & rem
                d = nb.bit_count()
                if d == 0:
                    rem ^= b
                    applied = True
                    if rem == 0:
                        return rem, cnt
                elif d == 1:
                    rem &= ~nb
                    rem ^= b
                    cnt += 1
                    applied = True
                    if rem == 0:
                        return rem, cnt
                    x &= rem
                x ^= b
            if not applied:
                break
        return rem, cnt

    def lb_matching(rem):
        lb = 0
        r = rem
        while r:
            b = r & -r
            nb = adj[b.bit_length() - 1] & r
            if nb:
                r &= ~b
                r &= ~(nb & -nb)
                lb += 1
            else:
                r ^= b
        return lb

    def pick_branch(rem):
        x = rem
        bv = 0
        bd = 1
        while x:
            b = x & -x
            x ^= b
            d = (adj[b.bit_length() - 1] & rem).bit_count()
            if d > bd:
                bd = d
                bv = b
        return bv

    def rec(rem, cnt):
        rem, cnt = reduce_all(rem, cnt)
        if rem == 0:
            if cnt < best[0]:
                best[0] = cnt
            return
        if cnt + lb_matching(rem) >= best[0]:
            return
        seen = memo.get(rem)
        if seen is not None and cnt >= seen:
            return
        memo[rem] = cnt
        bv = pick_branch(rem)
        nb = adj[bv.bit_length() - 1] & rem
        # exclude v: every neighbour must be taken
        rec(rem & ~bv & ~nb, cnt + nb.bit_count())
        # include v
        rec(rem & ~bv, cnt + 1)

    # initial upper bound: greedy cover
    rem, cnt = reduce_all((1 << n) - 1, 0)
    while rem:
        bv = pick_branch(rem)
        rem, cnt = reduce_all(rem & ~bv, cnt + 1)
    best[0] = cnt

    rec((1 << n) - 1, 0)
    return best[0]


def solve_graph(n, adj):
    """Split into connected components, solve each exactly, sum (isolated => 0)."""
    seen = 0
    total = 0
    for s in range(n):
        if seen >> s & 1:
            continue
        comp = 0
        stack = 1 << s
        seen |= stack
        while stack:
            b = stack & -stack
            stack ^= b
            comp |= b
            nb = adj[b.bit_length() - 1] & ~seen
            if nb:
                seen |= nb
                stack |= nb
        k = comp.bit_count()
        if k == 1:
            continue
        if k == n:
            total += solve_component(n, adj)
            continue
        idx = {}
        verts = []
        x = comp
        while x:
            b = x & -x
            x ^= b
            idx[b.bit_length() - 1] = len(verts)
            verts.append(b.bit_length() - 1)
        sub = [0] * k
        for i, v in enumerate(verts):
            nb = adj[v] & comp
            m2 = 0
            while nb:
                b = nb & -nb
                nb ^= b
                m2 |= 1 << idx[b.bit_length() - 1]
            sub[i] = m2
        total += solve_component(k, sub)
    return total


def compute(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        while pos < end:
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    return "\n".join(out) + "\n"


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        with open(args[0], "rb") as f:
            data = f.read()
        res = compute(data)
        with open(args[1], "w") as f:
            f.write(res)
        return
    if os.path.isdir("/input"):
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if names:
            if not os.path.isdir("/output"):
                os.makedirs("/output", exist_ok=True)
            for name in names:
                with open(os.path.join("/input", name), "rb") as f:
                    data = f.read()
                res = compute(data)
                stem = name[:-3]
                with open(os.path.join("/output", stem + ".out"), "w") as f:
                    f.write(res)
            return
    data = sys.stdin.buffer.read()
    sys.stdout.write(compute(data))


if __name__ == "__main__":
    main()
