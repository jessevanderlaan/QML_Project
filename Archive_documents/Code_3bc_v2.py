"""
ME44207 - Quantitative Methods for Logistics - Group Assignment Q2
Part 3b and 3c: Two-stage stochastic VRP(TW) with emergency charging, solved with Gurobi. (Standalone file)
Group 15: Duco van Raalte, Romme Wiemer, Jesse van der Laan, Tristan Roussou

Model of part 3A: identical to part 1A, but the fixed range constraint is replaced by a
scenario-specific range constraint with recourse (one scenario per month, equally likely):
    distance of v  <=  R_k * (1 + y[v,k])      for every vehicle v and month k,
and the expected emergency charging cost  sum_k p_k * P * y[v,k]  is added to the objective.

  x[i,j,v] : vehicle v drives i -> j                         (first stage)
  z[i,v]   : node i visited by v (i = 0: vehicle v used)     (first stage)
  T[i,v]   : start-of-service time of v at node i            (first stage)
  y[v,k]   : number of emergency recharges of v in month k   (second stage)

Needs geo_data.txt, geo_data_large.txt and range_data.txt in the same folder as this script.
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB

# ------------------------------------------------------------------ settings
GEO_FILE = "geo_data.txt"
GEO_LARGE_FILE = "geo_data_large.txt"
RANGE_FILE = "range_data.txt"
N_VEHICLES = 3             # fleet for part 3b (same as parts 1 and 2)
N_VEHICLES_LARGE = 6       # fleet for part 3c
PENALTIES = [1, 75, 200]   # low, medium and high penalty P per emergency recharge
TIME_LIMIT = 1800          # seconds (assignment: 30 min max)
SYMMETRY_BREAKING = True   # use vehicle v only if v-1 is used (not in 1A/2A/3A; only speeds up solving)
VERBOSE = False            # True = show full Gurobi log for every run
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
    c = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))  # Euclidean distance
    t = c.copy()                                                        # 1 distance unit = 1 time unit
    e = geo["READYTIME"].to_numpy(float)
    l = geo["DUETIME"].to_numpy(float)
    s = geo["SERVICETIME"].to_numpy(float)
    return n_nodes, xy, c, t, e, l, s


# ------------------------------------------------------------------ model
def solve_vrp(c, t, e, l, s, R, p, P, m, time_windows=True, time_limit=TIME_LIMIT, verbose=True):
    """Two-stage stochastic VRP(TW) with monthly ranges R[k] and penalty P per recharge.
    Returns None if no feasible solution."""
    n_nodes = c.shape[0]
    N = range(n_nodes)
    C = range(1, n_nodes)
    V = range(m)
    K = range(len(R))

    model = gp.Model("VRPTW_stochastic_recourse")
    model.Params.TimeLimit = time_limit
    model.Params.OutputFlag = 1 if verbose else 0

    # Without time windows T is only needed to eliminate subtours (constraint 7).
    # The range is no longer a hard limit (recharging is allowed), so the horizon is
    # bounded by the longest possible route: n_nodes arcs plus all service times.
    if time_windows:
        T_ub, T_lb = l.copy(), e.copy()
    else:
        T_ub = np.full(n_nodes, n_nodes * t.max() + s.sum())
        T_lb = np.zeros(n_nodes)

    # first stage: identical for every monthly scenario
    x = model.addVars(N, N, V, vtype=GRB.BINARY, name="x")
    z = model.addVars(N, V, vtype=GRB.BINARY, name="z")
    T = {(i, v): model.addVar(lb=T_lb[i], ub=T_ub[i], name=f"T_{i}_{v}")   # (9) as bounds
         for i in N for v in V}
    # second stage: one recourse decision per vehicle and month
    y = model.addVars(V, K, lb=0, vtype=GRB.INTEGER, name="y")              # (10)

    D = {v: gp.quicksum(c[i, j] * x[i, j, v] for i in N for j in N) for v in V}  # route distance of v

    # (1) objective: total distance + expected emergency charging cost
    model.setObjective(gp.quicksum(D[v] for v in V)
                       + gp.quicksum(p[k] * P * y[v, k] for v in V for k in K), GRB.MINIMIZE)

    # (2) every customer visited exactly once
    model.addConstrs((gp.quicksum(z[i, v] for v in V) == 1 for i in C), name="visit_once")
    # (3) flow conservation
    model.addConstrs((gp.quicksum(x[i, j, v] for j in N) == z[i, v] for i in N for v in V), name="out")
    model.addConstrs((gp.quicksum(x[j, i, v] for j in N) == z[i, v] for i in N for v in V), name="in")
    # (4) no self loops
    model.addConstrs((x[i, i, v] == 0 for i in N for v in V), name="noloop")
    # (5) used vehicle leaves depot to a customer
    model.addConstrs((gp.quicksum(x[0, j, v] for j in C) == z[0, v] for v in V), name="depot_out")
    # (6c) scenario range with recourse: full battery plus y[v,k] full recharges in month k
    model.addConstrs((D[v] <= R[k] * (1 + y[v, k]) for v in V for k in K), name="range_recourse")

    # (7) time propagation (also eliminates subtours), big-M per arc
    for v in V:
        for i in N:
            for j in C:
                if i == j:
                    continue
                M = T_ub[i] + s[i] + t[i, j] - T_lb[j]
                model.addConstr(T[j, v] >= T[i, v] + s[i] + t[i, j] - M * (1 - x[i, j, v]),
                                name=f"time_{i}_{j}_{v}")
    # (8) return to depot before closing time (only with time windows)
    if time_windows:
        for v in V:
            for i in C:
                M = max(T_ub[i] + s[i] + t[i, 0] - l[0], 0)
                model.addConstr(T[i, v] + s[i] + t[i, 0] <= l[0] + M * (1 - x[i, 0, v]),
                                name=f"return_{i}_{v}")

    if SYMMETRY_BREAKING:
        model.addConstrs((z[0, v] >= z[0, v + 1] for v in range(m - 1)), name="sym")

    t0 = time.time()
    model.optimize()
    comp_time = time.time() - t0

    if model.SolCount == 0:
        return None

    return dict(x={k: x[k].X for k in x}, T={k: T[k].X for k in T},
                y={k: int(round(y[k].X)) for k in y}, obj=model.ObjVal,
                time=comp_time, status=model.Status, gap=model.MIPGap)


# ------------------------------------------------------------------ post-processing
def extract_routes(sol, n_nodes, m):
    """Return {v: [0, a, b, ..., 0]} for used vehicles."""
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


def route_table(sol, routes, c, t, s, e, l):
    """One row per visited node: arrival, service start, waiting, time window, cumulative distance."""
    rows = []
    for v, route in routes.items():
        cum_dist = 0.0
        for k, node in enumerate(route):
            if k > 0:
                cum_dist += c[route[k - 1], node]
            if k == len(route) - 1:  # return to depot
                prev = route[k - 1]
                arrival = sol["T"][prev, v] + s[prev] + t[prev, 0]
                start = arrival
            else:
                start = sol["T"][node, v]
                arrival = (sol["T"][route[k - 1], v] + s[route[k - 1]] + t[route[k - 1], node]) if k > 0 else 0.0
            rows.append(dict(Vehicle=v + 1, Step=k, Node=node,
                             Arrival=round(arrival, 2),
                             ServiceStart=round(start, 2),
                             Wait=round(max(start - arrival, 0), 2),
                             Window=f"[{e[node]:.0f}, {l[node]:.0f}]",
                             CumDist=round(cum_dist, 2)))
    return pd.DataFrame(rows)


def charging_table(sol, routes, c, R, p, P, months):
    """One row per used vehicle and monthly scenario: range, recharges and penalty."""
    rows = []
    for v, route in routes.items():
        dist = sum(c[route[k], route[k + 1]] for k in range(len(route) - 1))
        for k, month in enumerate(months):
            recharges = sol["y"][v, k]
            if dist > R[k] * (1 + recharges) + 1e-5:
                raise ValueError(f"Range violation: vehicle {v + 1}, month {month}")
            rows.append(dict(Vehicle=v + 1, Month=month, Probability=round(p[k], 4),
                             Range=round(R[k], 2), Distance=round(dist, 2), Recharges=recharges,
                             Penalty_cost=round(P * recharges, 2),
                             Expected_penalty=round(p[k] * P * recharges, 4)))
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
        if i == 0:
            continue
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
    print(f"Plot saved to {filename}")


# ------------------------------------------------------------------ main
def run_part(part, geo_file, m, windows):
    geo, rng = read_data(geo_file, RANGE_FILE)
    n_nodes, xy, c, t, e, l, s = build_parameters(geo)
    R = rng["RANGE"].to_numpy(float)
    months = rng["MONTH"].tolist()
    p = np.full(len(R), 1 / len(R))         # equally likely monthly scenarios
    print(f"Part {part}: {n_nodes - 1} customers, fleet = {m} vehicles, {len(R)} monthly scenarios\n")

    summary = []
    for tw in windows:
        label = "with time windows" if tw else "without time windows"
        tag = "tw" if tw else "notw"
        for P in PENALTIES:
            name = f"P = {P}, {label}"
            print("#" * 90)
            print(f"Running: Part {part}, {name}")

            sol = solve_vrp(c, t, e, l, s, R, p, P, m, time_windows=tw,
                            time_limit=TIME_LIMIT, verbose=VERBOSE)
            if sol is None:
                print("   INFEASIBLE with the available fleet.")
                summary.append(dict(Windows=label, Penalty=P, Status="INFEASIBLE",
                                    Distance=np.nan, Vehicles_used=np.nan, Total_recharges=np.nan,
                                    Expected_recharges=np.nan, Expected_penalty=np.nan,
                                    Objective=np.nan, Time_s=np.nan, Gap_pct=np.nan))
                continue

            routes = extract_routes(sol, n_nodes, m)
            df = route_table(sol, routes, c, t, s, e, l)
            charges = charging_table(sol, routes, c, R, p, P, months)
            status = "OPTIMAL" if sol["status"] == GRB.OPTIMAL else "TIME LIMIT"

            distance = sum(c[r[k], r[k + 1]] for r in routes.values() for k in range(len(r) - 1))
            total_charges = sum(sol["y"].values())
            expected_charges = sum(p[k] * sol["y"][v, k] for v, k in sol["y"])
            expected_penalty = P * expected_charges
            if not np.isclose(distance + expected_penalty, sol["obj"], atol=1e-4):
                raise ValueError("Extracted costs do not match the Gurobi objective.")

            print(f"Status: {status} | Distance: {distance:.2f} | Vehicles used: {len(routes)}"
                  f" (fleet {m}) | Comp. time: {sol['time']:.2f} s | Gap: {100 * sol['gap']:.2f}%")
            print(f"Recharges over all scenarios: {total_charges} | Expected recharges per day:"
                  f" {expected_charges:.4f} | Expected penalty: {expected_penalty:.2f}"
                  f" | Objective: {sol['obj']:.2f}")
            for v, r in routes.items():
                dist = sum(c[r[k], r[k + 1]] for k in range(len(r) - 1))
                print(f"  Vehicle {v + 1}: {' -> '.join(map(str, r))}   (distance {dist:.2f})")
            print()
            print(df.to_string(index=False))
            print("\nEmergency charging per month (summed over used vehicles):")
            monthly = charges.groupby("Month", sort=False)[["Recharges", "Penalty_cost", "Expected_penalty"]].sum()
            print(monthly.round(4).to_string())

            fn = f"{tag}_penalty{P}"
            df.to_csv(f"part{part}_results_{fn}.csv", index=False)
            charges.to_csv(f"part{part}_charging_{fn}.csv", index=False)
            plot_solution(f"Part {part} - {name} (distance {distance:.2f})", xy, routes,
                          f"part{part}_plot_{fn}.png")

            summary.append(dict(Windows=label, Penalty=P, Status=status,
                                Distance=round(distance, 2), Vehicles_used=len(routes),
                                Total_recharges=total_charges,
                                Expected_recharges=round(expected_charges, 4),
                                Expected_penalty=round(expected_penalty, 2),
                                Objective=round(sol["obj"], 2),
                                Time_s=round(sol["time"], 2), Gap_pct=round(100 * sol["gap"], 2)))

    print("\n" + "=" * 90)
    print(f"SUMMARY PART {part.upper()}")
    print("=" * 90)
    summ = pd.DataFrame(summary)
    print(summ.to_string(index=False))
    summ.to_csv(f"part{part}_summary.csv", index=False)


def main():
    if RUN_3B:
        run_part("3b", GEO_FILE, N_VEHICLES, (True, False))
    if RUN_3C:
        run_part("3c", GEO_LARGE_FILE, N_VEHICLES_LARGE, (True,))


if __name__ == "__main__":
    main()
