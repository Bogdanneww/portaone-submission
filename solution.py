from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


class PuzzleSolver:
    def __init__(self, filename="source.txt"):
        self.filename = Path(filename)
        self.fragments = []
        self.nodes = []
        self.out_edges = {}
        self.in_edges = {}
        self.node_id = {}

    def load(self):
        if not self.filename.exists():
            raise FileNotFoundError(f"Input file not found: {self.filename}")

        with self.filename.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                value = line.strip()
                if not value:
                    continue
                if not all(c in "0123456789" for c in value):
                    raise ValueError(f"Line {line_no}: fragment must contain digits only")
                if len(value) < 2:
                    raise ValueError(f"Line {line_no}: fragment must contain at least 2 digits")
                self.fragments.append(value)

        if not self.fragments:
            raise ValueError("Input file contains no fragments")

        self.nodes = sorted({f[:2] for f in self.fragments} | {f[-2:] for f in self.fragments})
        self.node_id = {node: i for i, node in enumerate(self.nodes)}
        self.out_edges = {node: [] for node in self.nodes}
        self.in_edges = {node: [] for node in self.nodes}

        for e, value in enumerate(self.fragments):
            self.out_edges[value[:2]].append(e)
            self.in_edges[value[-2:]].append(e)

    def solve_milp(self):
        """Find an exact maximum-length trail."""
        E, V = len(self.fragments), len(self.nodes)

        # Variables:
        # x_e = use edge e
        # s_v = start vertex
        # t_v = end vertex
        # y_v = vertex is used
        # f_e = connectivity flow through edge e
        # r_v = number of active vertices if v is the start, otherwise 0
        X, S, T, Y, F, R = 0, E, E + V, E + 2 * V, E + 3 * V, E + 3 * V + E
        n = R + V

        c = np.zeros(n)
        c[X:X + E] = -1

        # x, s, t, y are binary; f and r are continuous.
        integrality = np.zeros(n, dtype=int)
        integrality[:F] = 1
        lower = np.zeros(n)
        upper = np.ones(n)
        upper[F:R] = V
        upper[R:] = V

        rows, lows, highs = [], [], []

        def add(coeffs, low, high):
            row = np.zeros(n)
            for i, value in coeffs.items():
                row[i] += value
            rows.append(row)
            lows.append(low)
            highs.append(high)

        # For every vertex: out - in = start - end.
        for v, node in enumerate(self.nodes):
            row = {}
            for e in self.out_edges[node]:
                row[X + e] = row.get(X + e, 0) + 1
            for e in self.in_edges[node]:
                row[X + e] = row.get(X + e, 0) - 1
            row[S + v] = row.get(S + v, 0) - 1
            row[T + v] = row.get(T + v, 0) + 1
            add(row, 0, 0)

        # Exactly one start and one end.
        add({S + v: 1 for v in range(V)}, 1, 1)
        add({T + v: 1 for v in range(V)}, 1, 1)

        # Selected edges and start/end vertices must be active.
        for e, value in enumerate(self.fragments):
            u, v = self.node_id[value[:2]], self.node_id[value[-2:]]
            add({X + e: 1, Y + u: -1}, -np.inf, 0)
            add({X + e: 1, Y + v: -1}, -np.inf, 0)
        for v in range(V):
            add({S + v: 1, Y + v: -1}, -np.inf, 0)
            add({T + v: 1, Y + v: -1}, -np.inf, 0)

        # r_v = q*s_v, where q = sum(y).
        # r <= V*s, r <= q, r >= q - V*(1-s)
        for v in range(V):
            q = {Y + j: -1 for j in range(V)}
            add({R + v: 1, S + v: -V}, -np.inf, 0)
            add({**q, R + v: 1}, -np.inf, 0)
            add({**q, R + v: 1, S + v: -V}, -V, np.inf)

        # Flow can use only selected edges.
        for e in range(E):
            add({F + e: 1, X + e: -V}, -np.inf, 0)

        # One unit of flow reaches every active vertex except the start.
        # At start, q units are supplied.
        for v, node in enumerate(self.nodes):
            row = {Y + v: -1, R + v: 1}
            for e in self.in_edges[node]:
                row[F + e] = row.get(F + e, 0) + 1
            for e in self.out_edges[node]:
                row[F + e] = row.get(F + e, 0) - 1
            add(row, 0, 0)

        result = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(
                np.asarray(rows), np.asarray(lows), np.asarray(highs)
            ),
            options={"presolve": True},
        )

        if not result.success:
            raise RuntimeError(f"MILP failed: {result.message}")

        return [e for e in range(E) if result.x[X + e] > 0.5]

    def reconstruct(self, selected):
        """Order the selected edges into one valid trail."""
        if not selected:
            return []

        out = {node: [] for node in self.nodes}
        indeg = {node: 0 for node in self.nodes}
        outdeg = {node: 0 for node in self.nodes}

        for e in selected:
            value = self.fragments[e]
            start, end = value[:2], value[-2:]
            out[start].append(e)
            outdeg[start] += 1
            indeg[end] += 1

        starts = [n for n in self.nodes if outdeg[n] == indeg[n] + 1]
        if len(starts) > 1:
            raise RuntimeError("Selected edges do not form an Euler trail")
        start = starts[0] if starts else self.fragments[selected[0]][:2]

        work = {node: edges[:] for node, edges in out.items()}
        stack = [(start, None)]
        reversed_trail = []

        while stack:
            node, incoming = stack[-1]
            if work[node]:
                e = work[node].pop()
                stack.append((self.fragments[e][-2:], e))
            else:
                stack.pop()
                if incoming is not None:
                    reversed_trail.append(incoming)

        trail = reversed_trail[::-1]
        if len(trail) != len(selected):
            raise RuntimeError("Selected edges cannot be arranged into one trail")
        return trail

    def build_result(self, trail):
        result = ""
        for i, e in enumerate(trail):
            result += self.fragments[e] if i == 0 else self.fragments[e][2:]
        return result

    def solve(self):
        self.load()
        selected = self.solve_milp()
        trail = self.reconstruct(selected)
        return self.build_result(trail), trail


def main():
    solver = PuzzleSolver()
    result, trail = solver.solve()
    print("=" * 72)
    print("PortaOne BaD-2026 Digital Puzzle")
    print("=" * 72)
    print(f"Input fragments : {len(solver.fragments)}")
    print(f"Used fragments  : {len(trail)}")
    print(f"Result length   : {len(result)}")
    print("=" * 72)
    print("Answer:")
    print(result)
    print("=" * 72)


if __name__ == "__main__":
    main()
