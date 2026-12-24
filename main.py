import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks):
    """Exact minimum set cover size for universe {0..U-1}, or -1."""
    full = (1 << U) - 1
    union = 0
    sets = []
    seen = set()
    for m in masks:
        m &= full
        union |= m
        if m and m not in seen:
            seen.add(m)
            sets.append(m)
    if union != full:
        return -1
    if U == 0:
        return 0

    taken = 0
    remaining = full

    # --- preprocessing reductions, iterated to a fixed point ---
    while True:
        sets = [s & remaining for s in sets]
        sets = [s for s in sets if s]
        # drop dominated sets (a subset of another set is never better)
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
        # cov[e] = bitmask of the sets covering element e
        cov = [0] * U
        for i, s in enumerate(sets):
            bit = 1 << i
            x = s
            while x:
                lsb = x & -x
                cov[lsb.bit_length() - 1] |= bit
                x ^= lsb
        # an element covered by exactly one set forces that set
        forced = -1
        rem = remaining
        while rem:
            lsb = rem & -rem
            c = cov[lsb.bit_length() - 1]
            if c & (c - 1) == 0:
                forced = c.bit_length() - 1
                break
            rem ^= lsb
        if forced >= 0:
            taken += 1
            remaining &= ~sets[forced]
            del sets[forced]
            continue
        # redundant elements: e is implied by b when every set covering b
        # also covers e (cov[b] subset of cov[e]); e needs no explicit
        # covering. Keep one representative of each coverage class.
        elems = []
        rem = remaining
        while rem:
            lsb = rem & -rem
            elems.append(lsb.bit_length() - 1)
            rem ^= lsb
        elems.sort(key=lambda e: cov[e].bit_count())
        drop = 0
        kept_elems = []
        for e in elems:
            ce = cov[e]
            implied = False
            for b in kept_elems:
                if cov[b] | ce == ce:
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

    # neigh[e] = union of the sets covering e (for the packing bound)
    neigh = [0] * U
    for s in sets:
        x = s
        while x:
            lsb = x & -x
            neigh[lsb.bit_length() - 1] |= s
            x ^= lsb

    # Permute element indices so packing order is 0,1,2,... (smallest
    # neighborhood first): the packing loop then runs once per packed
    # element instead of once per element.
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

    # elem_sets[e] = masks of sets covering e. Static lists stay valid in
    # the search: a used set never covers a still-uncovered element.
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
    max_size = max(s.bit_count() for s in sets)

    # --- root lower bound: packing in both index directions ---
    root_lb = (remaining.bit_count() + max_size - 1) // max_size
    for reverse in (False, True):
        cnt = 0
        x = remaining
        while x:
            if reverse:
                e = x.bit_length() - 1
            else:
                e = (x & -x).bit_length() - 1
            cnt += 1
            x &= ~neigh[e]
        if cnt > root_lb:
            root_lb = cnt

    # --- greedy upper bound ---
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
    if best > root_lb:
        for s in sets[:2]:
            g = greedy(s)
            if g < best:
                best = g
                if best <= root_lb:
                    break
    if best <= root_lb:
        return taken + best

    # MRV order: static candidate counts, rarest element first
    cand_count = [len(elem_sets[e]) for e in range(U)]
    mrv_order = sorted((e for e in range(U) if (remaining >> e) & 1),
                       key=lambda e: cand_count[e])
    # size_prefix[k] = most elements any k sets can cover (static sizes)
    size_prefix = [0]
    for sz in sorted((s.bit_count() for s in sets), reverse=True):
        size_prefix.append(size_prefix[-1] + sz)

    fail = {}  # uncovered mask -> largest k proven infeasible

    def dfs(uncovered, k, neigh=neigh, elem_sets=elem_sets,
            mrv_order=mrv_order, fail=fail, size_prefix=size_prefix):
        """Can `uncovered` be covered by at most k sets?"""
        if not uncovered:
            return True
        if k <= 0 or size_prefix[k] < uncovered.bit_count():
            return False
        prev = fail.get(uncovered)
        if prev is not None and prev >= k:
            return False
        # packing bound: elements no two of which share a set each need
        # a distinct set. Both index directions, stop once past k.
        cnt = 0
        x = uncovered
        while x and cnt <= k:
            cnt += 1
            x &= ~neigh[(x & -x).bit_length() - 1]
        if cnt > k:
            return False
        cnt = 0
        x = uncovered
        while x and cnt <= k:
            cnt += 1
            x &= ~neigh[x.bit_length() - 1]
        if cnt > k:
            return False
        # branch on the uncovered element with fewest covering sets
        chosen_e = -1
        for e in mrv_order:
            if (uncovered >> e) & 1:
                chosen_e = e
                break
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
            if dfs(uncovered & ~inter, k - 1):
                return True
        if k > fail.get(uncovered, -1):
            fail[uncovered] = k
        return False

    # iterative deepening from the lower bound up to the greedy cover
    k = root_lb
    while k < best:
        if dfs(remaining, k):
            return taken + k
        k += 1
    return taken + best


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out_path = None
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
    if not data:
        return
    nums = list(map(int, data.split()))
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
    text = "\n".join(out) + ("\n" if out else "")
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
