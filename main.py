import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    union = 0
    uniq = []
    seen = set()
    for m in masks:
        m &= full
        union |= m
        if m and m not in seen:
            seen.add(m)
            uniq.append(m)
    if union != full:
        return -1
    if U == 0:
        return 0

    taken = 0
    remaining = full
    sets = uniq

    # --- preprocessing reductions, iterated ---
    while True:
        # restrict to remaining, drop empty/dominated
        sets = [s & remaining for s in sets]
        sets = [s for s in sets if s]
        sets.sort(key=int.bit_count, reverse=True)
        kept = []
        for s in sets:
            dominated = False
            for k in kept:
                if s | k == k:
                    dominated = True
                    break
            if not dominated:
                kept.append(s)
        sets = kept
        if not remaining:
            return taken
        if not sets:
            return -1
        # coverage: element -> bitmask of set indices covering it
        cov = [0] * U
        for i, s in enumerate(sets):
            bit = 1 << i
            x = s
            while x:
                lsb = x & -x
                cov[lsb.bit_length() - 1] |= bit
                x ^= lsb
        # essential element: covered by exactly one set -> forced
        forced = -1
        rem = remaining
        while rem:
            lsb = rem & -rem
            e = lsb.bit_length() - 1
            c = cov[e]
            if c & (c - 1) == 0:
                forced = c.bit_length() - 1
                break
            rem ^= lsb
        if forced >= 0:
            taken += 1
            remaining &= ~sets[forced]
            del sets[forced]
            continue
        # redundant elements: a is implied by b when every set covering
        # b also covers a (cov[b] subset of cov[a]); a need not be covered
        # explicitly. Keep one representative of each equal-coverage class.
        elems = []
        rem = remaining
        while rem:
            lsb = rem & -rem
            elems.append(lsb.bit_length() - 1)
            rem ^= lsb
        # rarer coverage first: likely to imply others
        elems.sort(key=lambda e: cov[e].bit_count())
        drop = 0
        kept_elems = []
        for e in elems:
            ce = cov[e]
            implied = False
            for b in kept_elems:
                if cov[b] | ce == ce:  # cov[b] subset cov[e]
                    implied = True
                    break
            if implied:
                drop |= 1 << e
            else:
                kept_elems.append(e)
        if drop:
            remaining &= ~drop
            continue
        break

    if not remaining:
        return taken

    # --- structures for search ---
    M = len(sets)
    # element -> list of set masks covering it (static: a used set never
    # covers a still-uncovered element, so these lists stay valid)
    elem_sets = [[] for _ in range(U)]
    # neighborhood N(e) = union of sets covering e (for packing bound)
    neigh = [0] * U
    for s in sets:
        x = s
        while x:
            lsb = x & -x
            e = lsb.bit_length() - 1
            elem_sets[e].append(s)
            neigh[e] |= s
            x ^= lsb
    max_size = max(s.bit_count() for s in sets)

    # --- greedy upper bound (few deterministic variants) ---
    def greedy(start=None):
        uncovered = remaining
        chosen = []
        if start is not None:
            chosen.append(start)
            uncovered &= ~start
        while uncovered:
            best_s = 0
            best_c = -1
            for s in sets:
                c = (s & uncovered).bit_count()
                if c > best_c:
                    best_c = c
                    best_s = s
            if best_c <= 0:
                return 10 ** 9
            chosen.append(best_s)
            uncovered &= ~best_s
        # strip redundant sets, last-chosen first
        i = len(chosen) - 1
        while i >= 0:
            rest = 0
            for j, s in enumerate(chosen):
                if j != i:
                    rest |= s
            if rest & remaining == remaining:
                del chosen[i]
            i -= 1
        return len(chosen)

    best = greedy()
    # try seeding greedy with each of the largest few sets
    for s in sets[:2]:
        g = greedy(s)
        if g < best:
            best = g

    # Permute element indices so packing order is 0,1,2,...: the packing
    # loop then runs once per packed element instead of once per element.
    pack_order = sorted(
        (e for e in range(U) if (remaining >> e) & 1),
        key=lambda e: (neigh[e] & remaining).bit_count(),
    )
    new_idx = [-1] * U
    for i, e in enumerate(pack_order):
        new_idx[e] = i
    def remap(mask):
        out = 0
        x = mask
        while x:
            lsb = x & -x
            i = new_idx[lsb.bit_length() - 1]
            if i >= 0:
                out |= 1 << i
            x ^= lsb
        return out
    sets = [remap(s) for s in sets]
    remaining = remap(remaining)
    elem_sets = [[] for _ in range(U)]
    neigh = [0] * U
    for s in sets:
        x = s
        while x:
            lsb = x & -x
            e = lsb.bit_length() - 1
            elem_sets[e].append(s)
            neigh[e] |= s
            x ^= lsb

    # MRV order: static candidate counts, rarest first
    cand_count = [len(elem_sets[e]) for e in range(U)]
    mrv_order = sorted((e for e in range(U) if (remaining >> e) & 1),
                       key=lambda e: cand_count[e])

    memo = {}

    def search(uncovered, depth, neigh=neigh, elem_sets=elem_sets,
               mrv_order=mrv_order, memo=memo, max_size=max_size):
        nonlocal best
        if not uncovered:
            if depth < best:
                best = depth
            return
        # cheap bound first
        bits = uncovered.bit_count()
        lb = (bits + max_size - 1) // max_size
        if depth + lb >= best:
            return
        prev = memo.get(uncovered)
        if prev is not None and depth + prev >= best:
            return
        # packing bound, both index directions (cheap: one step per
        # packed element)
        need = best - depth
        cnt = 0
        x = uncovered
        while x and cnt < need:
            lsb = x & -x
            cnt += 1
            x &= ~neigh[lsb.bit_length() - 1]
        if cnt >= need:
            return
        if cnt > lb:
            lb = cnt
        cnt = 0
        x = uncovered
        while x and cnt < need:
            cnt += 1
            x &= ~neigh[x.bit_length() - 1]
        if cnt >= need:
            return
        if cnt > lb:
            lb = cnt
        # choose uncovered element with fewest covering sets
        chosen_e = -1
        for e in mrv_order:
            if (uncovered >> e) & 1:
                chosen_e = e
                break
        # candidate sets, best new coverage first, drop dominated ones
        inters = [s & uncovered for s in elem_sets[chosen_e]]
        inters.sort(key=int.bit_count, reverse=True)
        pruned = []
        for inter in inters:
            dominated = False
            for kept_inter in pruned:
                if inter | kept_inter == kept_inter:
                    dominated = True
                    break
            if not dominated:
                pruned.append(inter)
        for inter in pruned:
            search(uncovered & ~inter, depth + 1)
            if depth + lb >= best:
                break
        proven = best - depth
        if proven > memo.get(uncovered, 0):
            memo[uncovered] = proven

    search(remaining, 0)
    return taken + best


def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    nums = list(map(int, data))
    pos = 0
    T = nums[pos]
    pos += 1
    out = []
    for _ in range(T):
        if pos + 1 >= len(nums):
            break
        U = nums[pos]
        M = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for j in range(k):
                m |= 1 << nums[pos + j]
            pos += k
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
