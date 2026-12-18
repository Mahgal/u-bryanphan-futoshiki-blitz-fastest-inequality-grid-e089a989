#!/usr/bin/env python3
"""Futoshiki Blitz: fastest inequality-grid solver (Python 3.13).

Domain propagation over bitmasks: singleton elimination across row/column
peers, inequality bound tightening through empty cells (a < b caps a below
b's maximum and floors b above a's minimum), hidden singles in every row
and column, static chain bounds from the inequality DAG, then MRV
branching (ties broken by inequality degree). Search runs first under a
node budget; only a puzzle that blows the budget pays for root probing
(drop any value whose assignment contradicts propagation) and re-search,
so easy puzzles never carry probing's cost and hard minimal-clue
puzzles still collapse before the deep search.
"""
import os
import sys

sys.setrecursionlimit(10000)


def read_input() -> bytes:
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        with open(os.path.join("/input", sorted(names)[0]), "rb") as fh:
            return fh.read()
    return sys.stdin.buffer.read()


def write_output(text: str) -> None:
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        stem = sorted(names)[0][:-3]
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", stem + ".out"), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


class _Budget(Exception):
    pass


class Puzzle:
    __slots__ = ("n", "m", "full", "peers", "less", "greater", "units",
                 "degree", "nodes", "budget")

    def __init__(self, n, inequalities):
        self.n = n
        self.m = n * n
        self.full = (1 << n) - 1
        peers = []
        for r in range(n):
            for c in range(n):
                ps = [r * n + cc for cc in range(n) if cc != c]
                ps += [rr * n + c for rr in range(n) if rr != r]
                peers.append(ps)
        self.peers = peers
        self.less = [[] for _ in range(self.m)]     # less[a]: cells b with a < b
        self.greater = [[] for _ in range(self.m)]  # greater[b]: cells a with a < b
        for a, b in inequalities:
            self.less[a].append(b)
            self.greater[b].append(a)
        units = []
        for r in range(n):
            units.append([r * n + c for c in range(n)])
        for c in range(n):
            units.append([r * n + c for r in range(n)])
        self.units = units
        self.degree = [len(self.less[i]) + len(self.greater[i])
                       for i in range(self.m)]
        self.nodes = 0
        self.budget = 0

    def chain_bounds(self):
        """Static [lo, hi] per cell from longest inequality chains."""
        n, m = self.n, self.m
        lo = [1] * m
        hi = [n] * m
        # Relax repeatedly; chains are at most m long but in practice tiny.
        for _ in range(m):
            changed = False
            for a in range(m):
                for b in self.less[a]:
                    if lo[b] < lo[a] + 1:
                        lo[b] = lo[a] + 1
                        changed = True
                    if hi[a] > hi[b] - 1:
                        hi[a] = hi[b] - 1
                        changed = True
            if not changed:
                break
        return lo, hi

    def propagate(self, dom, queue):
        """Tighten dom in place. queue holds cells whose domain changed.
        Returns False on contradiction."""
        peers, less, greater, units, full = (
            self.peers, self.less, self.greater, self.units, self.full)
        while True:
            while queue:
                i = queue.pop()
                di = dom[i]
                if not di:
                    return False
                if di & (di - 1) == 0:  # singleton: clear peers
                    for p in peers[i]:
                        dp = dom[p]
                        if dp & di:
                            if dp == di:
                                return False
                            dom[p] = dp & ~di
                            queue.append(p)
                # Inequality bounds through this cell.
                lo_i = (di & -di).bit_length()   # smallest value in dom[i]
                hi_i = di.bit_length()           # largest value in dom[i]
                for b in less[i]:                # i < b: b must exceed lo_i
                    keep = full ^ ((1 << lo_i) - 1)  # values > lo_i
                    db = dom[b] & keep
                    if db != dom[b]:
                        if not db:
                            return False
                        dom[b] = db
                        queue.append(b)
                for a in greater[i]:             # a < i: a must stay below hi_i
                    keep = (1 << (hi_i - 1)) - 1     # values < hi_i
                    da = dom[a] & keep
                    if da != dom[a]:
                        if not da:
                            return False
                        dom[a] = da
                        queue.append(a)
            # Hidden singles: a value with exactly one home in a unit.
            assigned = False
            for unit in units:
                once = 0
                twice = 0
                for i in unit:
                    di = dom[i]
                    twice |= once & di
                    once |= di
                if once != full:
                    return False
                singles = once & ~twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit:
                            if dom[i] != bit:
                                dom[i] = bit
                                queue.append(i)
                                assigned = True
                            break
            if not assigned:
                return True

    def probe(self, dom):
        """Root probing: drop values that contradict under propagation."""
        changed = True
        while changed:
            changed = False
            for i in range(self.m):
                di = dom[i]
                if di & (di - 1) == 0:
                    continue
                bits = di
                while bits:
                    bit = bits & -bits
                    bits ^= bit
                    trial = dom[:]
                    trial[i] = bit
                    if not self.propagate(trial, [i]):
                        dom[i] &= ~bit
                        if not dom[i]:
                            return False
                        changed = True
            if changed and not self.propagate(dom, list(range(self.m))):
                return False
        return True

    def search(self, dom):
        self.nodes += 1
        if self.budget and self.nodes > self.budget:
            raise _Budget
        # MRV: smallest domain larger than one, degree breaks ties.
        best = -1
        best_key = (99, 0)
        degree = self.degree
        for i in range(self.m):
            di = dom[i]
            if di & (di - 1):
                key = (di.bit_count(), -degree[i])
                if key < best_key:
                    best_key = key
                    best = i
        if best < 0:
            return dom
        bits = dom[best]
        while bits:
            bit = bits & -bits
            bits ^= bit
            trial = dom[:]
            trial[best] = bit
            if self.propagate(trial, [best]):
                solved = self.search(trial)
                if solved is not None:
                    return solved
        return None

    def solve(self, givens):
        lo, hi = self.chain_bounds()
        dom = []
        for i, g in enumerate(givens):
            if g:
                dom.append(1 << (g - 1))
            else:
                mask = ((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1)
                dom.append(mask & self.full)
        if not self.propagate(dom, list(range(self.m))):
            raise ValueError("unsolvable puzzle")
        self.nodes = 0
        self.budget = 2500
        try:
            solved = self.search(dom)
        except _Budget:
            if not self.probe(dom):
                raise ValueError("unsolvable puzzle")
            self.nodes = 0
            self.budget = 0
            solved = self.search(dom)
        if solved is None:
            raise ValueError("unsolvable puzzle")
        return [d.bit_length() for d in solved]


def main() -> None:
    nums = list(map(int, read_input().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        grid = Puzzle(n, inequalities).solve(givens)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    write_output("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
