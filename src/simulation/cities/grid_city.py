"""
Grid city factory.

Builds a rectangular grid of city blocks for initial iteration and testing.

Layout (block_size=100m, 3 columns × 3 rows):
  Intersections at every grid node.
  Horizontal streets run West→East.
  Vertical streets run South→North.
  All streets are bidirectional, 50 km/h limit, `lanes_per_direction`
  through lanes per direction (+1 left-turn lane if `left_turn_lanes`).
  Signalised intersections at every interior node.
  Spawn/despawn points at every border node.

Coordinate system: origin at bottom-left corner, meters.

         N
         |
  W ---- + ---- E
         |
         S

  (0,0) is SW corner; x increases East, y increases North.
"""
from __future__ import annotations

from src.simulation.enums import PavementCondition, VehicleType
from src.simulation.models.city import City, CityBounds
from src.simulation.models.geometry import Point2D
from src.simulation.models.intersection import Intersection
from src.simulation.models.spawn_point import SpawnPoint, DespawnPoint, SpawnKind
from src.simulation.models.street import Street
from src.simulation.models.signal_controller import SignalController, Stage
from src.simulation.models.traffic_light import TrafficLight


LEFT_TURNS = frozenset({"left", "u_turn"})


def _lane_turns(through_lanes: int, left_lane: bool) -> list[frozenset[str]]:
    """Allowed turns per lane, centre lane first."""
    if left_lane:
        rest = _lane_turns(through_lanes, False)
        # The through lanes no longer turn left
        rest = [frozenset(t - LEFT_TURNS) or frozenset({"through"}) for t in rest]
        if through_lanes == 1:
            rest = [frozenset({"through", "right"})]
        return [LEFT_TURNS] + rest
    if through_lanes == 1:
        return [frozenset()]  # single lane: any turn
    turns = [frozenset({"through"}) for _ in range(through_lanes)]
    turns[0] = LEFT_TURNS | {"through"}
    turns[-1] = frozenset({"through", "right"})
    return turns


def build_grid_city(
    cols: int = 4,
    rows: int = 4,
    block_size: float = 100.0,      # meters per block
    max_speed_kmh: float = 50.0,
    green_ns: float = 30.0,         # green duration for N-S traffic
    green_ew: float = 30.0,         # green duration for E-W traffic
    yellow: float = 4.0,
    all_red: float = 2.0,
    # Vehicles / minute per border entry at traffic_level 1.0. Calibrated
    # so that 1.0 is a peak hour at ~90 % of the default single-lane 4×4
    # grid's capacity (~5,000 veh/h network-wide); above ~1.15 it saturates.
    spawn_rate: float = 4.4,
    residential_rate: tuple[float, float] = (0.3, 1.1),  # veh/min per house
    lanes_per_direction: int = 1,   # through lanes per direction
    left_turn_lanes: bool = False,  # add an exclusive left-turn lane (centre)
    protected_left: bool = False,   # left arrows in their own stage (no permitted left)
    lane_width: float = 3.5,
) -> City:
    """
    Build a `cols × rows` block grid city.
    Node count: (cols+1) × (rows+1).

    Lane use (lane 0 = centre, right-hand traffic):
      - exclusive left lane: lane 0 left/U-turn only, the rest through,
        the kerb lane also right;
      - otherwise, with several lanes: lane 0 left + through, kerb lane
        through + right, middle lanes through.
    With `protected_left` each signal runs four stages: NS left arrows,
    NS through/right, EW left arrows, EW through/right.
    """
    lanes = lanes_per_direction + (1 if left_turn_lanes else 0)
    lane_turns = _lane_turns(lanes_per_direction, left_turn_lanes)
    city = City(
        name=f"Grid {cols}×{rows}",
        bounds=CityBounds(
            min_x=0,
            min_y=0,
            max_x=cols * block_size,
            max_y=rows * block_size,
        ),
    )

    # ------------------------------------------------------------------
    # 1. Create intersections at every grid node
    # ------------------------------------------------------------------
    # intersections[col][row]
    nodes: list[list[Intersection]] = []
    for col in range(cols + 1):
        col_nodes: list[Intersection] = []
        for row in range(rows + 1):
            x = col * block_size
            y = row * block_size
            is_border = (col == 0 or col == cols or row == 0 or row == rows)
            node = Intersection(
                name=f"I({col},{row})",
                position=Point2D(x, y),
                stop_line_distance=3.0,
                # Border nodes are unsignalised entry/exit points
                # Interior nodes will get signals below
            )
            city.add_intersection(node)
            col_nodes.append(node)
        nodes.append(col_nodes)

    # ------------------------------------------------------------------
    # 2. Create streets
    # ------------------------------------------------------------------

    # Handles to wire signal approaches: h[(col,row)] = street from node
    # (col,row) to (col+1,row); v[(col,row)] = street from (col,row) to (col,row+1)
    h: dict[tuple[int, int], Street] = {}
    v: dict[tuple[int, int], Street] = {}

    # Horizontal streets (West→East) — one per row, spanning each block
    for row in range(rows + 1):
        for col in range(cols):
            west_node = nodes[col][row]
            east_node = nodes[col + 1][row]
            street = Street(
                name=f"H({col},{row})→({col+1},{row})",
                nodes=[Point2D(west_node.position.x, west_node.position.y),
                       Point2D(east_node.position.x, east_node.position.y)],
                start_intersection_id=west_node.id,
                end_intersection_id=east_node.id,
                is_bidirectional=True,
                lanes_per_direction=lanes,
                width=2 * lanes * lane_width,
                lane_turns={True: lane_turns, False: lane_turns},
                max_speed_kmh=max_speed_kmh,
                pavement_condition=PavementCondition.GOOD,
                zone="urban_grid",
            )
            city.add_street(street)
            h[(col, row)] = street
            west_node.add_street(street.id)
            east_node.add_street(street.id)

    # Vertical streets (South→North)
    for col in range(cols + 1):
        for row in range(rows):
            south_node = nodes[col][row]
            north_node = nodes[col][row + 1]
            street = Street(
                name=f"V({col},{row})→({col},{row+1})",
                nodes=[Point2D(south_node.position.x, south_node.position.y),
                       Point2D(north_node.position.x, north_node.position.y)],
                start_intersection_id=south_node.id,
                end_intersection_id=north_node.id,
                is_bidirectional=True,
                lanes_per_direction=lanes,
                width=2 * lanes * lane_width,
                lane_turns={True: lane_turns, False: lane_turns},
                max_speed_kmh=max_speed_kmh,
                pavement_condition=PavementCondition.GOOD,
                zone="urban_grid",
            )
            city.add_street(street)
            v[(col, row)] = street
            south_node.add_street(street.id)
            north_node.add_street(street.id)

    # ------------------------------------------------------------------
    # 3. Signals at interior intersections
    #    One controller per node with two stages (N-S, E-W) and one signal
    #    head per approach. Each head knows the street it governs.
    # ------------------------------------------------------------------
    for col in range(1, cols):
        for row in range(1, rows):
            node = nodes[col][row]
            from_south = v[(col, row - 1)]   # vehicles heading north (90°)
            from_north = v[(col, row)]       # heading south (270°)
            from_west = h[(col - 1, row)]    # heading east (0°)
            from_east = h[(col, row)]        # heading west (180°)

            for street, bearing in (
                (from_south, 90.0), (from_north, 270.0),
                (from_west, 0.0), (from_east, 180.0),
            ):
                city.add_traffic_light(TrafficLight(
                    position=node.position,
                    orientation_deg=bearing,
                    intersection_id=node.id,
                    controlled_street_id=street.id,
                ))
                if protected_left:
                    city.add_traffic_light(TrafficLight(
                        position=node.position,
                        orientation_deg=bearing,
                        intersection_id=node.id,
                        controlled_street_id=street.id,
                        controlled_turns=LEFT_TURNS,
                    ))

            if protected_left:
                def arrows(*sts: Street) -> frozenset[tuple[str, str]]:
                    return frozenset((st.id, t) for st in sts for t in LEFT_TURNS)

                def straight(*sts: Street) -> frozenset[tuple[str, str]]:
                    return frozenset(
                        (st.id, t) for st in sts for t in ("through", "right")
                    )

                stages = [
                    Stage("NS-left", movements=arrows(from_south, from_north), min_green=5),
                    Stage("NS", movements=straight(from_south, from_north)),
                    Stage("EW-left", movements=arrows(from_west, from_east), min_green=5),
                    Stage("EW", movements=straight(from_west, from_east)),
                ]
                greens = [10.0, green_ns, 10.0, green_ew]
            else:
                stages = [
                    Stage("NS", frozenset({from_south.id, from_north.id})),
                    Stage("EW", frozenset({from_west.id, from_east.id})),
                ]
                greens = [green_ns, green_ew]
            city.add_signal_controller(SignalController(
                intersection_id=node.id,
                stages=stages,
                fixed_green=greens,
                yellow=yellow,
                all_red=all_red,
            ))

    # ------------------------------------------------------------------
    # 3b. Unsignalised T-junctions on the perimeter: the perimeter road is
    #     the main road (has priority); the side street yields. Without
    #     this, the right-hand rule makes perimeter traffic yield to every
    #     side street and the border jams.
    # ------------------------------------------------------------------
    for col in range(cols + 1):
        for row in range(rows + 1):
            on_x_edge = col in (0, cols)
            on_y_edge = row in (0, rows)
            if on_x_edge == on_y_edge:
                continue  # interior node (signalised) or corner (2 legs)
            node = nodes[col][row]
            if on_y_edge:   # south/north edge: the horizontal road is main
                main = [h[(c, row)] for c in (col - 1, col) if (c, row) in h]
            else:           # west/east edge: the vertical road is main
                main = [v[(col, r)] for r in (row - 1, row) if (col, r) in v]
            node.priority_street_ids = [st.id for st in main]

    # ------------------------------------------------------------------
    # 4. Spawn / Despawn points
    #
    # Two kinds:
    #   a) CITY_BORDER — at border nodes (traffic entering/exiting the map)
    #   b) RESIDENTIAL — mid-block on interior streets (houses, garages)
    # ------------------------------------------------------------------

    # 4a. Border spawn/despawn
    border_nodes: list[tuple[Intersection, float]] = []  # (node, entry_heading)

    # South edge: heading = 90° (northbound entry)
    for col in range(cols + 1):
        border_nodes.append((nodes[col][0], 90.0))

    # North edge: heading = 270° (southbound entry)
    for col in range(cols + 1):
        border_nodes.append((nodes[col][rows], 270.0))

    # West edge: heading = 0° (eastbound entry)
    for row in range(1, rows):
        border_nodes.append((nodes[0][row], 0.0))

    # East edge: heading = 180° (westbound entry)
    for row in range(1, rows):
        border_nodes.append((nodes[cols][row], 180.0))

    for node, heading in border_nodes:
        street_id = node.street_ids[0] if node.street_ids else ""

        sp = SpawnPoint(
            name=f"Spawn@{node.name}",
            position=Point2D(node.position.x, node.position.y),
            kind=SpawnKind.CITY_BORDER,
            street_id=street_id,
            street_progress=0.0,
            heading=heading,
            spawn_rate=spawn_rate,
        )
        city.add_spawn_point(sp)

        dp = DespawnPoint(
            name=f"Despawn@{node.name}",
            position=Point2D(node.position.x, node.position.y),
            kind=SpawnKind.CITY_BORDER,
            street_id=street_id,
            street_progress=1.0,
            intersection_id=node.id,
            capture_radius=8.0,
        )
        city.add_despawn_point(dp)

    # 4b. Mid-block residential spawn/despawn on some interior streets.
    #     These simulate houses/garages: low spawn rate, mostly cars.
    import random as _random
    rng = _random.Random(42)  # deterministic layout

    residential_weights = {
        VehicleType.CAR.value:        0.85,
        VehicleType.MOTORCYCLE.value: 0.10,
        VehicleType.VAN.value:        0.05,
    }

    all_streets = list(city.streets.values())
    # Pick ~30 % of interior horizontal streets for residential spawn points
    interior_streets = [
        s for s in all_streets
        if s.zone == "urban_grid"
    ]
    chosen = rng.sample(interior_streets, k=max(1, len(interior_streets) // 3))

    for street in chosen:
        # Place a spawn point at a random position between 20%–80% of the street
        progress = rng.uniform(0.2, 0.8)
        pos, heading = street.point_at_distance(progress * street.length)

        sp = SpawnPoint(
            name=f"House@{street.name}:{progress:.0%}",
            position=pos,
            kind=SpawnKind.RESIDENTIAL,
            street_id=street.id,
            street_progress=progress,
            heading=heading,
            spawn_rate=rng.uniform(*residential_rate),  # much lower than border
            vehicle_type_weights=residential_weights,
        )
        city.add_spawn_point(sp)

        dp = DespawnPoint(
            name=f"Home@{street.name}:{progress:.0%}",
            position=pos,
            kind=SpawnKind.RESIDENTIAL,
            street_id=street.id,
            street_progress=progress,
            capture_radius=5.0,
        )
        city.add_despawn_point(dp)

    # Compute intersection square sizes from crossing street widths
    city.compute_intersection_sizes()

    return city
