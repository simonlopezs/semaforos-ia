#!/usr/bin/env python3
"""
Entry point for the traffic simulation.

Usage:
    python run_simulation.py [--traffic 0.5] [--speed 1.0] [--cols 3] [--rows 3]

Controls:
    ↑/↓    Increase/decrease traffic level
    +/-    Increase/decrease simulation speed
    P      Pause/resume
    R      Reset simulation
    Wheel  Zoom at the mouse pointer (0 resets the view)
    Drag   Pan the map
    Hover  Show the street name
    ESC    Quit
"""
import argparse
import sys

import pygame

from src.simulation.config import SimulationConfig
from src.simulation.cities.grid_city import build_grid_city
from src.simulation.cities.osm_city import build_osm_city
from src.simulation.demand import FLAT_PROFILE, WEEKDAY_PROFILE, DemandModel
from src.simulation.eod_demand import apply_eod_demand
from src.simulation.simulator import Simulator
from src.simulation.renderer import Renderer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semáforos IA — Traffic Simulation")
    p.add_argument("--traffic", type=float, default=0.8,
                   help="Traffic level: 1.0 = peak hour near the grid's capacity")
    p.add_argument("--speed", type=float, default=1.0, help="Simulation speed multiplier")
    p.add_argument("--city", default=None,
                   help="Network JSON of a real map (data/cities/*.json); default: grid")
    p.add_argument("--cols", type=int, default=4, help="Grid columns")
    p.add_argument("--rows", type=int, default=4, help="Grid rows")
    p.add_argument("--block", type=float, default=120.0, help="Block size in meters")
    p.add_argument("--max-vehicles", type=int, default=3000, help="Max concurrent vehicles")
    p.add_argument("--lanes", type=int, default=1, help="Through lanes per direction")
    p.add_argument("--left-lanes", action="store_true", help="Exclusive left-turn lanes")
    p.add_argument("--arrows", action="store_true", help="Protected left-turn stages (green arrow)")
    p.add_argument("--profile", choices=["flat", "weekday"], default="flat",
                   help="Demand by time of day")
    p.add_argument("--start-hour", type=float, default=8.0, help="Simulated clock at start")
    p.add_argument("--demand", choices=["profile", "eod"], default="profile",
                   help="With --city: 'eod' = real working-day trips from the EOD 2010 survey")
    p.add_argument("--month", type=int, default=None, choices=range(1, 13), metavar="1-12",
                   help="With --demand eod: month factor (February ≈ summer peak)")
    p.add_argument("--growth", type=float, default=None,
                   help="With --demand eod: vehicle-trip growth 2010 → today (default 1.5)")
    return p.parse_args()


def build_simulation(args: argparse.Namespace) -> tuple[Simulator, Renderer]:
    config = SimulationConfig(
        traffic_level=args.traffic,
        time_scale=args.speed,
        max_vehicles=args.max_vehicles,
    )

    if args.city:
        city = build_osm_city(args.city)
    else:
        city = build_grid_city(
            cols=args.cols,
            rows=args.rows,
            block_size=args.block,
            lanes_per_direction=args.lanes,
            left_turn_lanes=args.left_lanes or args.arrows,
            protected_left=args.arrows,
        )

    if args.city and args.demand == "eod":
        kw = {} if args.growth is None else {"growth": args.growth}
        demand, info = apply_eod_demand(city, args.city, month=args.month,
                                        start_hour=args.start_hour, **kw)
        print("EOD demand:", info)
    else:
        profile = WEEKDAY_PROFILE if args.profile == "weekday" else FLAT_PROFILE
        demand = DemandModel(profile=dict(profile), start_hour=args.start_hour)
    sim = Simulator(city, config, demand=demand)
    renderer = Renderer(config)
    return sim, renderer


def main() -> None:
    args = parse_args()
    sim, renderer = build_simulation(args)
    paused = False
    # Physics runs in fixed steps regardless of frame rate, so the window
    # shows exactly what a headless (training) run would compute.
    pending = 0.0

    try:
        while True:
            dt = renderer.tick()
            sim_dt = dt * sim.config.time_scale

            # --- Events ---
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.MOUSEWHEEL:
                    mx, my = pygame.mouse.get_pos()
                    renderer.zoom_at(mx, my, 1.15 ** event.y)
                elif event.type == pygame.MOUSEMOTION and (
                    event.buttons[0] or event.buttons[1] or event.buttons[2]
                ):
                    renderer.pan(*event.rel)
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    elif event.key == pygame.K_p:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        sim, renderer = build_simulation(args)
                        paused = False
                        pending = 0.0
                    elif event.key == pygame.K_UP:
                        sim.config.traffic_level = min(5.0, sim.config.traffic_level + 0.1)
                    elif event.key == pygame.K_DOWN:
                        sim.config.traffic_level = max(0.0, sim.config.traffic_level - 0.1)
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        sim.config.time_scale = min(10.0, sim.config.time_scale + 0.5)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        sim.config.time_scale = max(0.0, sim.config.time_scale - 0.5)
                    elif event.key == pygame.K_0:
                        renderer.reset_view()
                    elif event.key == pygame.K_t:
                        renderer.show_routes = not renderer.show_routes

            # --- Update ---
            if not paused:
                step = sim.config.physics_dt
                # Cap catch-up after a stall so the window stays responsive
                pending = min(pending + sim_dt, 20 * step)
                while pending >= step:
                    sim.tick(step)
                    pending -= step

            # --- Render ---
            renderer.render(sim)

    except KeyboardInterrupt:
        pass
    finally:
        renderer.destroy()


if __name__ == "__main__":
    main()
