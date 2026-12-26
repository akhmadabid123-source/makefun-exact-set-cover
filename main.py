import os
import sys

sys.setrecursionlimit(10000)


def solve_one(universe, masks):
    full = (1 << universe) - 1
    masks = [m for m in dict.fromkeys(masks) if m]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop dominated sets: a subset of another set is never needed.
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        if not any(m | k == k for k in kept):
            kept.append(m)
    masks = kept
    if full in masks:
        return 1
    # Sets covering each element (largest first), and each element's
    # co-cover mask: every element some set covers together with it.
    covering = [[] for _ in range(universe)]
    co = [0] * universe
    for m in masks:
        x = m
        while x:
            bit = x & -x
            e = bit.bit_length() - 1
            covering[e].append(m)
            co[e] |= m
            x ^= bit
    # Greedy upper bound.
    rem = full
    best = 0
    while rem:
        gain = max(masks, key=lambda m: (m & rem).bit_count())
        rem &= ~gain
        best += 1
    # Size lower bound by remaining element count: the fewest of the
    # largest subsets whose sizes add up to that many elements.
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    lb_by_bits = [0] * (universe + 1)
    total = 0
    used = 0
    for bits in range(1, universe + 1):
        while total < bits:
            total += sizes[used]
            used += 1
        lb_by_bits[bits] = used

    def packing(rem):
        # Elements no two of which share a subset each need their own.
        count = 0
        while rem:
            bit = rem & -rem
            count += 1
            rem &= ~co[bit.bit_length() - 1]
        return count

    lower = max(packing(full), lb_by_bits[universe])
    if lower >= best:
        return best
    failed = {}

    def search(rem, slots):
        if not rem:
            return True
        if slots <= 0 or lb_by_bits[rem.bit_count()] > slots:
            return False
        if packing(rem) > slots:
            return False
        prev = failed.get(rem)
        if prev is not None and prev >= slots:
            return False
        # Branch on the uncovered element covered by the fewest sets:
        # one of those sets is in every cover.
        choice = None
        x = rem
        while x:
            bit = x & -x
            cands = covering[bit.bit_length() - 1]
            if choice is None or len(cands) < len(choice):
                choice = cands
                if len(cands) <= 2:
                    break
            x ^= bit
        for m in choice:
            if search(rem & ~m, slots - 1):
                return True
        if prev is None or slots > prev:
            failed[rem] = slots
        return False

    # Iterative deepening from the lower bound upward.
    for k in range(lower, best):
        failed.clear()
        if search(full, k):
            return k
    return best


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        universe, count = nums[pos], nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            k = nums[pos]
            pos += 1
            mask = 0
            for e in nums[pos:pos + k]:
                mask |= 1 << e
            pos += k
            masks.append(mask)
        out.append(str(solve_one(universe, masks)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        with open(os.path.join(in_dir, names[0]), "rb") as fh:
            data = fh.read()
        with open(os.path.join(out_dir, names[0][:-3] + ".out"), "w") as fh:
            fh.write(run(data))
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
