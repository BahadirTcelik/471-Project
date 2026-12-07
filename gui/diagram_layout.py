"""Automatic single-line diagram layout: where every bus bar, branch and symbol goes.

Case files carry no coordinates, so the drawing is computed from the topology alone. The aim is a
readable, angular (orthogonal) single-line diagram:

1. Rows: a bus sits in row k when it is k branches away from the slack (breadth-first search over
   all branches, in service or not, so taking a line out does not reshuffle the drawing). Every
   branch then joins buses of the same row or of neighbouring rows, so no line has to pass a bus bar.
2. Order inside a row: barycentre heuristic (sort by the mean position of the neighbours in the row
   above, then below, a few sweeps), which removes most crossings.
3. Each bus bar is as wide as it needs: one slot for its devices (generator, slack, load, shunt)
   at the left end, then one slot per branch, ordered by where the other end lies.
4. Routing in the gap between two rows, top to bottom (no two zones overlap):
       loads and shunts of the upper row | channels of branches going down |
       channels of branches inside the lower row | generators of the lower row
   A branch going down leaves its slot, runs across its own channel and drops into the slot on the
   lower bar. Vertical runs use branch slots only, never device slots, so they miss every symbol.

No Qt here (plain Python, testable). Coordinates are abstract units with y growing downwards; the
view scales them to pixels.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

ROW_H = 3.6          # distance between rows
SLOT = 0.6           # spacing of connection slots along a bar
LABEL = 2.6          # room left of each bar for the bus name and |V|
GAP = 0.8            # free space between neighbouring bars
LOAD_ZONE = 1.0      # below a bar: load arrows and shunt symbols
DOWN_ZONE = (1.1, 1.75)     # below the upper row: channels of branches going down
SAME_ZONE = (1.25, 1.75)    # above a row: channels of branches inside that row (measured upwards)
GEN_ZONE = 1.1       # above a bar: generator / external grid symbols


@dataclass
class BusBox:
    name: str
    row: int
    x: float              # centre of the bar
    y: float
    width: float
    device_x: float       # x of the device slot (left end)
    has_device: bool

    @property
    def left(self) -> float:
        return self.x - self.width / 2

    @property
    def right(self) -> float:
        return self.x + self.width / 2


@dataclass
class BranchRoute:
    kind: str                         # "line" or "trafo"
    id: int
    a: str                            # from / hv bus
    b: str                            # to / lv bus
    in_service: bool
    points: list[tuple[float, float]] = field(default_factory=list)   # orthogonal polyline
    symbol_at: tuple[float, float] | None = None                      # transformer symbol centre
    symbol_vertical: bool = True                                      # symbol on a vertical run


@dataclass
class Layout:
    buses: dict[str, BusBox]
    branches: list[BranchRoute]
    slack: str | None

    def bounds(self) -> tuple[float, float, float, float]:
        xs = [b.left - LABEL for b in self.buses.values()] + [b.right for b in self.buses.values()]
        ys = [b.y for b in self.buses.values()]
        for br in self.branches:
            xs += [p[0] for p in br.points]
            ys += [p[1] for p in br.points]
        return min(xs), min(ys) - ROW_H / 2, max(xs), max(ys) + ROW_H / 2


def _branches(net) -> list[BranchRoute]:
    out = []
    for ln in net["Line"].itertuples(index=False):
        out.append(BranchRoute("line", int(ln.id), ln.from_node, ln.to_node, bool(ln.in_service)))
    for tr in net["Transformer"].itertuples(index=False):
        out.append(BranchRoute("trafo", int(tr.id), tr.hv_node, tr.lv_node, bool(tr.in_service)))
    return out


def _rows(names: list[str], adj: dict[str, list[str]], slack: str | None) -> dict[str, int]:
    """BFS layers from the slack; every other island starts in the next free row."""
    row: dict[str, int] = {}
    order = ([slack] if slack else []) + names
    next_row = 0
    for start in order:
        if start in row:
            continue
        row[start] = next_row
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in row:
                    row[v] = row[u] + 1
                    q.append(v)
        next_row = max(row.values()) + 1
    return row


def build_layout(net) -> Layout:
    names = list(net["Node"]["name"])
    pos_in_file = {n: i for i, n in enumerate(names)}
    branches = [b for b in _branches(net) if b.a in pos_in_file and b.b in pos_in_file and b.a != b.b]
    adj: dict[str, list[str]] = defaultdict(list)
    for br in branches:
        adj[br.a].append(br.b)
        adj[br.b].append(br.a)
    for n in names:                                    # deterministic: neighbours in file order
        adj[n] = sorted(set(adj[n]), key=pos_in_file.get)
    eg = net["ExternalGrid"]
    slack = eg["node"].iloc[0] if len(eg) else None
    devices = (set(net["Generator"]["node"]) | set(net["Load"]["node"]) | set(net["Shunt"]["node"])
               | set(eg["node"]))

    # 1-2) rows and order inside rows
    row = _rows(names, adj, slack)
    rows: dict[int, list[str]] = defaultdict(list)
    for n in names:
        rows[row[n]].append(n)
    order = {n: i for r in rows.values() for i, n in enumerate(r)}
    for sweep in range(8):
        down = sweep % 2 == 0
        for r in (sorted(rows) if down else sorted(rows, reverse=True)):
            ref = r - 1 if down else r + 1

            def barycentre(n, ref=ref):
                nb = [order[m] for m in adj[n] if row[m] == ref]
                return sum(nb) / len(nb) if nb else order[n]
            rows[r].sort(key=barycentre)
            for i, n in enumerate(rows[r]):
                order[n] = i

    # 3) bar widths and positions (each row centred on x = 0)
    degree = defaultdict(int)
    for br in branches:
        degree[br.a] += 1
        degree[br.b] += 1
    buses: dict[str, BusBox] = {}
    for r, members in rows.items():
        x = 0.0
        boxes = []
        for n in members:
            w = SLOT * (degree[n] + 1 + (n in devices))
            x += LABEL
            boxes.append((n, x + w / 2, w))
            x += w + GAP
        shift = x / 2
        for n, cx, w in boxes:
            left = cx - shift - w / 2
            buses[n] = BusBox(n, r, cx - shift, r * ROW_H, w, left + SLOT, n in devices)

    # 4) slots for branches, ordered by where the other end is
    slot: dict[tuple[str, int], float] = {}
    for n, box in buses.items():
        mine = [i for i, br in enumerate(branches) if n in (br.a, br.b)]
        mine.sort(key=lambda i: (buses[branches[i].b if branches[i].a == n else branches[i].a].x, i))
        first = box.left + SLOT * (1 + box.has_device)
        for k, i in enumerate(mine):
            slot[(n, i)] = first + k * SLOT

    # 5) orthogonal routes
    down_count, same_count = defaultdict(int), defaultdict(int)
    for br in branches:
        ra, rb = row[br.a], row[br.b]
        if ra == rb:
            same_count[ra] += 1
        else:
            down_count[min(ra, rb)] += 1
    down_k, same_k = defaultdict(int), defaultdict(int)
    for i, br in enumerate(branches):
        a, b = br.a, br.b
        if row[a] > row[b]:
            a, b = b, a                                  # a = upper bus
        xa, xb = slot[(a, i)], slot[(b, i)]
        ya, yb = buses[a].y, buses[b].y
        if row[a] == row[b]:
            lo, hi = SAME_ZONE
            k, n = same_k[row[a]], same_count[row[a]]
            same_k[row[a]] += 1
            yc = ya - (lo + (hi - lo) * (k + 1) / (n + 1))
            br.points = [(xa, ya), (xa, yc), (xb, yc), (xb, yb)]
            br.symbol_at, br.symbol_vertical = ((xa + xb) / 2, yc), False
        else:
            lo, hi = DOWN_ZONE
            k, n = down_k[row[a]], down_count[row[a]]
            down_k[row[a]] += 1
            yc = ya + lo + (hi - lo) * (k + 1) / (n + 1)
            if abs(xa - xb) < 1e-9:
                br.points = [(xa, ya), (xa, yb)]          # straight drop
            else:
                br.points = [(xa, ya), (xa, yc), (xb, yc), (xb, yb)]
            br.symbol_at = (xb, (yc + yb) / 2)
    return Layout(buses, branches, slack)
