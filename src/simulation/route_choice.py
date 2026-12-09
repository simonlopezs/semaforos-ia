"""
Route choice: every vehicle decides, at each intersection it passes, which
way to keep going to its destination (docs/supuestos-modelo.md, supuesto 1).

Each vehicle gets a profile when it is created, in configurable shares
(SimulationConfig.route_profile_shares):

  navigator   Waze / Google Maps: knows the travel time of every street,
              averaged over the last minutes (as the real apps, which lag),
              and takes the fastest way. Changes its route only if the new
              one saves more than `route_min_gain_frac` AND `route_min_gain_s`.
  planned     Picks the fastest route with no traffic when it leaves and
              keeps it, however congested it gets.
  erratic     Knows no traffic; at every intersection it judges the options
              with a random error (lognormal, `route_erratic_sigma`), so it
              sometimes picks a worse street.

The decision for intersection N is taken when the vehicle enters the street
that leads to N: it needs the street ahead to pick its lane in time.

Travel times. Each directed street keeps an estimate of the time to drive
it: its free-flow time (speed limit) until vehicles report the time they
took; then an exponential average with time constant `route_info_window_s`.
A street that is blocked reports nothing (nobody leaves it), so at each
refresh the estimate is at least the time the oldest vehicle on it has
already spent there. Navigators route on cost-to-go tables (one backward
Dijkstra per destination), rebuilt every `route_refresh_s`.
"""
from __future__ import annotations

import heapq
import itertools
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulation.models.street import Street
    from src.simulation.models.vehicle import Vehicle
    from src.simulation.simulator import Simulator

NAVIGATOR, PLANNED, ERRATIC = "navigator", "planned", "erratic"
PROFILES = (NAVIGATOR, PLANNED, ERRATIC)


class RouteChoice:
    def __init__(self, sim: Simulator):
        self.sim = sim
        cfg = sim.config
        shares = {p: float(cfg.route_profile_shares.get(p, 0.0)) for p in PROFILES}
        total = sum(shares.values()) or 1.0
        self.shares = [(p, shares[p] / total) for p in PROFILES]
        self.window_s = cfg.route_info_window_s
        self.refresh_s = cfg.route_refresh_s
        self.min_gain_frac = cfg.route_min_gain_frac
        self.min_gain_s = cfg.route_min_gain_s
        self.sigma = cfg.route_erratic_sigma
        self.reroutes = 0

        router = sim.router
        self.router = router
        # Directed edges: (street id, from node) → (to node, free-flow s)
        self.ff: dict[tuple[str, str], float] = {}
        self.rev: dict[str, list[tuple[str, str]]] = {}   # to node → [(from, street)]
        for node in sim.city.intersections:
            for nxt, _, sid in router.neighbours(node):
                self.ff[(sid, node)] = router.free_flow_time(sid)
                self.rev.setdefault(nxt, []).append((node, sid))
        self.est: dict[tuple[str, str], float] = dict(self.ff)
        self._last_obs: dict[tuple[str, str], float] = {}
        self.live: dict[tuple[str, str], float] = dict(self.ff)
        self._next_refresh = 0.0
        self._ctg_live: dict[str, dict[str, float]] = {}
        self._ctg_ff: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------
    # Profiles and the route at departure
    # ------------------------------------------------------------------

    def assign_profile(self, v: Vehicle) -> None:
        r = self.sim.rng.random()
        acc = 0.0
        for p, share in self.shares:
            acc += share
            if r < acc:
                v.route_profile = p
                return
        v.route_profile = self.shares[-1][0]

    def departure_cost(self, v: Vehicle):
        """Edge cost for the vehicle's first route: navigators see traffic."""
        if v.route_profile == NAVIGATOR:
            self._maybe_refresh()
            live = self.live
            return lambda sid, node: live[(sid, node)]
        ff = self.ff
        return lambda sid, node: ff[(sid, node)]

    # ------------------------------------------------------------------
    # Travel-time estimates
    # ------------------------------------------------------------------

    def on_leave_street(self, v: Vehicle, street: Street, from_node: str) -> None:
        """A vehicle drove the whole street: report how long it took."""
        if v.street_partial:
            return
        now = self.sim.time
        key = (street.id, from_node)
        if key not in self.est:
            return
        took = now - v.street_entered_at
        last = self._last_obs.get(key)
        a = 0.5 if last is None else 1.0 - math.exp(-(now - last) / self.window_s)
        self.est[key] += a * (took - self.est[key])
        self._last_obs[key] = now

    def _maybe_refresh(self) -> None:
        now = self.sim.time
        if now < self._next_refresh:
            return
        self._next_refresh = now + self.refresh_s
        live = dict(self.est)
        streets = self.sim.city.streets
        for v in self.sim.city.vehicles.values():
            if not v.current_street_id or v.street_partial:
                continue
            st = streets.get(v.current_street_id)
            if st is None:
                continue
            key = (st.id, st.entry_intersection(v.forward))
            spent = now - v.street_entered_at
            if spent > live.get(key, 0.0):
                live[key] = spent
        self.live = live
        self._ctg_live.clear()

    def _cost_to_go(self, target: str, live: bool) -> dict[str, float]:
        """Seconds from every node to `target` (backward Dijkstra)."""
        cache = self._ctg_live if live else self._ctg_ff
        table = cache.get(target)
        if table is not None:
            return table
        w = self.live if live else self.ff
        dist = {target: 0.0}
        counter = itertools.count()
        pq = [(0.0, next(counter), target)]
        done: set[str] = set()
        while pq:
            d, _, node = heapq.heappop(pq)
            if node in done:
                continue
            done.add(node)
            for prev, sid in self.rev.get(node, ()):
                nd = d + w[(sid, prev)]
                if nd < dist.get(prev, math.inf):
                    dist[prev] = nd
                    heapq.heappush(pq, (nd, next(counter), prev))
        cache[target] = dist
        return dist

    # ------------------------------------------------------------------
    # Decision at each intersection
    # ------------------------------------------------------------------

    def on_enter_street(self, v: Vehicle, street: Street) -> None:
        """`v` just entered `street`: decide where to go after its end."""
        route = v.planned_route
        if route is None or route.on_final_street or v.route_profile == PLANNED:
            return
        ids = route.intersection_ids
        k = route.current_index
        if k >= len(ids) - 1:
            return  # the node ahead is the last one: nothing to choose
        node, target = ids[k], ids[-1]
        if node != street.exit_intersection(v.forward):
            return
        if v.route_profile == NAVIGATOR:
            self._maybe_refresh()
            ctg = self._cost_to_go(target, live=True)
            w = self.live
            best_next, best = self._best_next(node, street.id, ctg, w, None)
            if best_next is None or best_next == ids[k + 1]:
                return
            current = self._path_cost(ids[k:], w)
            gain = current - best
            if gain <= self.min_gain_s or gain <= self.min_gain_frac * current:
                return
        else:  # ERRATIC
            ctg = self._cost_to_go(target, live=False)
            best_next, _ = self._best_next(node, street.id, ctg, self.ff, self.sim.rng)
            if best_next is None or best_next == ids[k + 1]:
                return
        path = self._follow(best_next, target, ctg, self.live if v.route_profile == NAVIGATOR
                            else self.ff)
        if path is None:
            return
        route.intersection_ids = ids[:k + 1] + path   # a new list resets nav caches
        self.reroutes += 1

    def _best_next(self, node, came_by, ctg, w, rng):
        best_next, best = None, math.inf
        for nxt, _, sid in self.router.neighbours(node):
            if sid == came_by or nxt not in ctg:
                continue  # no U-turn onto the street it came by
            edge = w[(sid, node)]
            c = edge + ctg[nxt]
            if rng is not None:
                c *= rng.lognormvariate(0.0, self.sigma)
            if c < best:
                best_next, best = nxt, c
        return best_next, best

    def _follow(self, start: str, target: str, ctg, w) -> list[str] | None:
        """Nodes from `start` to `target` along the cost-to-go table."""
        path = [start]
        node = start
        seen = {start}
        while node != target:
            nxt_best, c_best = None, math.inf
            for nxt, _, sid in self.router.neighbours(node):
                if nxt not in ctg:
                    continue
                c = w[(sid, node)] + ctg[nxt]
                if c < c_best:
                    nxt_best, c_best = nxt, c
            if nxt_best is None or nxt_best in seen:
                return None
            path.append(nxt_best)
            seen.add(nxt_best)
            node = nxt_best
        return path

    def _path_cost(self, nodes: list[str], w) -> float:
        total = 0.0
        for a, b in zip(nodes, nodes[1:]):
            sid = self.router.street_between(a, b)
            if sid is None:
                return math.inf
            total += w.get((sid, a), math.inf)
        return total
