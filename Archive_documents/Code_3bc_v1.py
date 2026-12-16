"""
ME44207 - Quantitative Methods for Logistics - Group Assignment Q2
Part 3b and 3c: Stochastic VRP(TW) with emergency charging.
Group 15: Duco van Raalte, Romme Wiemer, Jesse van der Laan, Tristan Roussou

Standalone implementation of Part 3A:
    x[i,j,v] : vehicle v travels from i to j (first stage)
    z[i,v]   : node i is visited by v (i = 0: vehicle v used)
    T[i,v]   : start-of-service time (i = 0: departure time)
    y[v,k]   : number of emergency recharges in month k (second stage)

Place the original geo_data.txt, geo_data_large.txt and range_data.txt
in the same working directory as this file.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB

# ------------------------------------------------------------------ settings
GEO_FILE = "geo_data.txt"
GEO_LARGE_FILE = "geo_data_large.txt"
RANGE_FILE = "range_data.txt"
N_VEHICLES = 3
N_VEHICLES_LARGE = 6       # available fleet for Part 3c; adjust if needed
PENALTIES = [1, 75, 200]   # low, medium and high penalty per emergency recharge
TIME_LIMIT = 1800
SYMMETRY_BREAKING = True
VERBOSE = False
RUN_3B = True
RUN_3C = True


# ------------------------------------------------------------------ data
def read_data(geo_file, range_file):
    geo = pd.read_csv(geo_file, sep=r"\s+", header=None, engine="python",
                      names=["LOC_ID", "XCOORD", "YCOORD", "READYTIME", "DUETIME", "SERVICETIME"])
    rng = pd.read_csv(range_file, sep=r"\s+", header=None, names=["MONTH", "RANGE"])
    return geo, rng


def build_parameters(geo):
    n_nodes = len(geo)
    xy = geo[["XCOORD", "YCOORD"]].to_numpy(float)
    c = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    t = c.copy()  # one distance unit equals one time unit
    e = geo["READYTIME"].to_numpy(float)
    l = geo["DUETIME"].to_numpy(float)
    s = geo["SERVICETIME"].to_numpy(float)
    return n_nodes, xy, c, t, e, l, s


# ------------------------------------------------------------------ model
def solve_vrp(c, t, e, l, s, R, p, P, m, time_windows=True):
    n_nodes = c.shape[0]
    N = range(n_nodes)
    C = range(1, n_nodes)
    V = range(m)
    K = range(len(R))

    model = gp.Model("VRPTW_stochastic_recourse")
    model.Params.TimeLimit = TIME_LIMIT
    model.Params.MIPGap = 0
    model.Params.OutputFlag = int(VERBOSE)

    # Without time windows, use a horizon independent of the battery range.
    # A route contains at most n_nodes arcs and all customer service times.
    if time_windows:
        T_ub, T_lb = l.copy(), e.copy()
    else:
        H = n_nodes * t.max() + s.sum()
        T_ub = np.full(n_nodes, H)
        T_lb = np.zeros(n_nodes)

    # First-stage decisions (identical for every monthly scenario).
    x = model.addVars(N, N, V, vtype=GRB.BINARY, name="x")
    z = model.addVars(N, V, vtype=GRB.BINARY, name="z")
    T = {(i, v): model.addVar(lb=T_lb[i], ub=T_ub[i], name=f"T_{i}_{v}")
         for i in N for v in V}

    # Second-stage decisions (different for every vehicle and month).
    y = model.addVars(V, K, lb=0, vtype=GRB.INTEGER, name="y")

    # Total driving distance and expected emergency charging penalty.
    D = {v: gp.quicksum(c[i, j] * x[i, j, v] for i in N for j in N) for v in V}
    model.setObjective(gp.quicksum(D[v] for v in V)
                       + gp.quicksum(p[k] * P * y[v, k] for v in V for k in K),
                       GRB.MINIMIZE)

    # Every customer is visited exactly once.
    model.addConstrs((gp.quicksum(z[i, v] for v in V) == 1 for i in C), name="visit_once")

    # Flow conservation at customer nodes.
    model.addConstrs((gp.quicksum(x[i, j, v] for j in N) == z[i, v]
                      for i in C for v in V), name="out")
    model.addConstrs((gp.quicksum(x[j, i, v] for j in N) == z[i, v]
                      for i in C for v in V), name="in")
    model.addConstrs((x[i, i, v] == 0 for i in N for v in V), name="noloop")

    # A used vehicle leaves and returns to the depot once.
    model.addConstrs((gp.quicksum(x[0, j, v] for j in C) == z[0, v] for v in V), name="depot_out")
    model.addConstrs((gp.quicksum(x[i, 0, v] for i in C) == z[0, v] for v in V), name="depot_in")

    # Scenario-specific range: initial full battery plus full recharges.
    # This replaces the fixed and chance-constrained range limits.
    model.addConstrs((D[v] <= R[k] * (1 + y[v, k])
                      for v in V for k in K), name="range_recourse")

    # Time propagation and subtour elimination, with arc-specific big-M.
    for v in V:
        for i in N:
            for j in C:
                if i == j:
                    continue
                M = max(0, T_ub[i] + s[i] + t[i, j] - T_lb[j])
                model.addConstr(T[j, v] >= T[i, v] + s[i] + t[i, j]
                                - M * (1 - x[i, j, v]), name=f"time_{i}_{j}_{v}")

    # Return to the depot before closing, only with time windows.
    if time_windows:
        for v in V:
            for i in C:
                M = max(0, l[i] + s[i] + t[i, 0] - l[0])
                model.addConstr(T[i, v] + s[i] + t[i, 0]
                                <= l[0] + M * (1 - x[i, 0, v]), name=f"return_{i}_{v}")

    if SYMMETRY_BREAKING:
        model.addConstrs((z[0, v] >= z[0, v + 1] for v in range(m - 1)), name="sym")

    model.optimize()

    status_names = {GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE",
                    GRB.TIME_LIMIT: "TIME LIMIT", GRB.INF_OR_UNBD: "INF_OR_UNBD"}
    sol = dict(status=status_names.get(model.Status, str(model.Status)),
               time=model.Runtime, nodes=int(model.NodeCount), feasible=model.SolCount > 0)
    if sol["feasible"]:
        sol.update(x={key: x[key].X for key in x},
                   y={key: int(round(y[key].X)) for key in y},
                   obj=model.ObjVal, gap=model.MIPGap)
    model.dispose()
    return sol


# ------------------------------------------------------------------ post-processing
def extract_routes(sol, n_nodes, m):
    x = sol["x"]
    routes = {}
    for v in range(m):
        nxt = [j for j in range(1, n_nodes) if x[0, j, v] > 0.5]
        if not nxt:
            continue
        route, cur = [0], nxt[0]
        while cur != 0:
            route.append(cur)
            cur = next(j for j in range(n_nodes) if x[cur, j, v] > 0.5)
        route.append(0)
        routes[v] = route
    return routes


def route_table(routes, c, t, s, e, l, tw):
    """Earliest feasible service schedule, including necessary waiting."""
    rows = []
    for v, route in routes.items():
        cum_dist = 0.0
        start = e[0] if tw else 0.0
        for k, node in enumerate(route):
            if k == 0:
                arrival = start
            else:
                prev = route[k - 1]
                cum_dist += c[prev, node]
                arrival = start + s[prev] + t[prev, node]
                start = max(arrival, e[node]) if tw and node != 0 else arrival
            if tw and start > l[node] + 1e-5:
                raise ValueError(f"Time-window violation: vehicle {v + 1}, node {node}")
            rows.append(dict(Vehicle=v + 1, Step=k, Node=node, Arrival=arrival,
                             ServiceStart=start, Wait=start - arrival, CumDist=cum_dist))
    return pd.DataFrame(rows)


def charging_table(sol, routes, c, R, p, P, months):
    """One row per used vehicle and monthly scenario."""
    rows = []
    for v, route in routes.items():
        dist = sum(c[i, j] for i, j in zip(route[:-1], route[1:]))
        for k, month in enumerate(months):
            recharges = sol["y"][v, k]
            rows.append(dict(Vehicle=v + 1, Month=month, Probability=p[k], Range=R[k],
                             Distance=dist, Recharges=recharges,
                             Penalty_cost=P * recharges, Expected_penalty=p[k] * P * recharges))
            if dist > R[k] * (1 + recharges) + 1e-5:
                raise ValueError(f"Range violation: vehicle {v + 1}, month {month}")
    return pd.DataFrame(rows)


def plot_solution(name, xy, routes, filename):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10.colors
    for v, r in routes.items():
        pts = xy[r]
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=colors[v % 10], lw=1.8, ms=5,
                label=f"Vehicle {v + 1}")
        for k in range(len(r) - 1):
            ax.annotate("", xy=pts[k + 1], xytext=pts[k],
                        arrowprops=dict(arrowstyle="->", color=colors[v % 10], lw=1.5))
    for i, (px, py) in enumerate(xy):
        if i != 0:
            ax.annotate(str(i), (px, py), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.scatter(*xy[0], marker="s", s=140, c="black", zorder=5, label="Depot (0)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(name)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ experiments
def run_cases(part, geo_file, m, windows):
    geo, rng = read_data(geo_file, RANGE_FILE)
    n_nodes, xy, c, t, e, l, s = build_parameters(geo)
    R = rng["RANGE"].to_numpy(float)
    months = rng["MONTH"].tolist()
    p = np.full(len(R), 1 / len(R))  # equal scenario probabilities
    summary = []

    for tw in windows:
        label = "with time windows" if tw else "without time windows"
        tag = "tw" if tw else "notw"
        for P in PENALTIES:
            print("\n" + "=" * 90, flush=True)
            print(f"Part {part} | {label} | P = {P} | {m} vehicles available", flush=True)
            sol = solve_vrp(c, t, e, l, s, R, p, P, m, time_windows=tw)
            row = dict(Part=part, Windows=label, Penalty=P, Vehicles_available=m,
                       Status=sol["status"], Time_s=sol["time"], BB_nodes=sol["nodes"])
            if not sol["feasible"]:
                print(f"No feasible solution found. Status: {sol['status']}")
                summary.append(row)
                pd.DataFrame(summary).to_csv(f"part{part}_summary.csv", index=False)
                continue

            routes = extract_routes(sol, n_nodes, m)
            visits = route_table(routes, c, t, s, e, l, tw)
            charges = charging_table(sol, routes, c, R, p, P, months)
            distance = sum(c[i, j] for r in routes.values() for i, j in zip(r[:-1], r[1:]))
            total_charges = sum(sol["y"].values())
            expected_charges = sum(p[k] * sol["y"][v, k] for v, k in sol["y"])
            expected_penalty = P * expected_charges
            if not np.isclose(distance + expected_penalty, sol["obj"], atol=1e-5):
                raise ValueError("Extracted costs do not match the Gurobi objective.")

            print(f"Status: {sol['status']} | Distance: {distance:.2f} | Vehicles used: {len(routes)}")
            print(f"Recharges across scenarios: {total_charges} | Expected recharges: {expected_charges:.4f}")
            print(f"Expected penalty: {expected_penalty:.2f} | Objective: {sol['obj']:.2f}")
            print(f"Computational time: {sol['time']:.3f} s | MIP gap: {100 * sol['gap']:.4f}%")
            for v, r in routes.items():
                dist = sum(c[i, j] for i, j in zip(r[:-1], r[1:]))
                print(f"  Vehicle {v + 1}: {' -> '.join(map(str, r))} (distance {dist:.2f})")

            # Monthly charging occurrences, summed across the used vehicles.
            monthly = charges.groupby("Month", sort=False)[["Recharges", "Penalty_cost", "Expected_penalty"]].sum()
            print("\nMonthly emergency charging:")
            print(monthly.round(2).to_string())

            fn = f"part{part}_{tag}_penalty{P}"
            visits.round(4).to_csv(f"{fn}_routes.csv", index=False)
            charges.round(6).to_csv(f"{fn}_charging.csv", index=False)
            plot_solution(f"Part {part} - P = {P}, {label} (distance {distance:.2f})",
                          xy, routes, f"{fn}.png")

            row.update(Distance=distance, Vehicles_used=len(routes), Total_recharges=total_charges,
                       Expected_recharges=expected_charges, Expected_penalty=expected_penalty,
                       Objective=sol["obj"], Gap_pct=100 * sol["gap"])
            summary.append(row)
            pd.DataFrame(summary).to_csv(f"part{part}_summary.csv", index=False)

    print(f"\nSUMMARY PART {part.upper()}")
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def main():
    if RUN_3B:
        run_cases("3b", GEO_FILE, N_VEHICLES, (False, True))
    if RUN_3C:
        run_cases("3c", GEO_LARGE_FILE, N_VEHICLES_LARGE, (True,))


if __name__ == "__main__":
    main()
