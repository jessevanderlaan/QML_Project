"""
ME44207 - Group Assignment Q2
Part 3d: alternative recourse strategy - proportional backup penalty.

Same first-stage model as part 3a (routing plan fixed for the whole year), but the
second-stage recourse is changed. Instead of an integer number of full recharges
y[v,k] that each restore a full month's range R[k] (part 3a), a continuous variable
o[v,k] tracks exactly how many distance units vehicle v is short of completing its
route in month k. The idea: a backup/relief vehicle is sent out to cover the
remaining distance, so its cost should scale with that remaining distance, not
jump in full-R[k] steps.

  x[i,j,v] : vehicle v drives i -> j                         (first stage)
  z[i,v]   : node i visited by v (i = 0: vehicle v is used)   (first stage)
  T[i,v]   : start-of-service time of v at node i             (first stage)
  o[v,k]   : distance vehicle v is short in month k           (second stage, continuous >= 0)

Only the "with time windows" case is considered, as asked in the assignment.
Needs geo_data.txt and range_data.txt in the same folder as this script.
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB

GEO_FILE = "geo_data.txt"
RANGE_FILE = "range_data.txt"
N_VEHICLES = 3
PENALTIES_Q = [0.01, 1, 40]   # low, medium, high penalty per unit of shortfall distance
TIME_LIMIT = 1800


def read_data(geo_file, range_file):
    geo = pd.read_csv(geo_file, sep=r"\s+", header=None,
                       names=["LOC_ID", "XCOORD", "YCOORD", "READYTIME", "DUETIME", "SERVICETIME"])
    rng = pd.read_csv(range_file, sep=r"\s+", header=None, names=["MONTH", "RANGE"])
    return geo, rng


def build_parameters(geo):
    n_nodes = len(geo)
    xy = geo[["XCOORD", "YCOORD"]].to_numpy(float)
    c = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    t = c.copy()
    e = geo["READYTIME"].to_numpy(float)
    l = geo["DUETIME"].to_numpy(float)
    s = geo["SERVICETIME"].to_numpy(float)
    return n_nodes, xy, c, t, e, l, s


def solve_vrp_3d(c, t, e, l, s, R, p, Q, m, time_limit=TIME_LIMIT, verbose=True):
    """VRPTW with proportional backup-vehicle recourse. Time windows only."""
    n_nodes = c.shape[0]
    N = range(n_nodes)
    C = range(1, n_nodes)
    V = range(m)
    K = range(len(R))

    model = gp.Model("VRPTW_recourse_3d")
    model.Params.TimeLimit = time_limit
    model.Params.OutputFlag = 1 if verbose else 0

    x = model.addVars(N, N, V, vtype=GRB.BINARY, name="x")
    z = model.addVars(N, V, vtype=GRB.BINARY, name="z")
    T = {(i, v): model.addVar(lb=e[i], ub=l[i], name=f"T_{i}_{v}") for i in N for v in V}
    o = model.addVars(V, K, lb=0, vtype=GRB.CONTINUOUS, name="o")   # (20) recourse variable

    D = {v: gp.quicksum(c[i, j] * x[i, j, v] for i in N for j in N) for v in V}

    # (19) objective: total distance + expected backup penalty
    model.setObjective(gp.quicksum(D[v] for v in V)
                        + gp.quicksum(p[k] * Q * o[v, k] for v in V for k in K), GRB.MINIMIZE)

    model.addConstrs((gp.quicksum(z[i, v] for v in V) == 1 for i in C), name="visit_once")
    model.addConstrs((gp.quicksum(x[i, j, v] for j in N) == z[i, v] for i in N for v in V), name="out")
    model.addConstrs((gp.quicksum(x[j, i, v] for j in N) == z[i, v] for i in N for v in V), name="in")
    model.addConstrs((x[i, i, v] == 0 for i in N for v in V), name="noloop")
    model.addConstrs((gp.quicksum(x[0, j, v] for j in C) == z[0, v] for v in V), name="depot_out")

    # (21) scenario range with proportional recourse
    model.addConstrs((D[v] <= R[k] + o[v, k] for v in V for k in K), name="range_recourse")

    for v in V:
        for i in N:
            for j in C:
                if i == j:
                    continue
                M = max(l[i] + s[i] + t[i, j] - e[j], 0)
                model.addConstr(T[j, v] >= T[i, v] + s[i] + t[i, j] - M * (1 - x[i, j, v]),
                                 name=f"time_{i}_{j}_{v}")
    for v in V:
        for i in C:
            M = max(l[i] + s[i] + t[i, 0] - l[0], 0)
            model.addConstr(T[i, v] + s[i] + t[i, 0] <= l[0] + M * (1 - x[i, 0, v]), name=f"return_{i}_{v}")

    model.addConstrs((z[0, v] >= z[0, v + 1] for v in range(m - 1)), name="sym")  # speeds up solving only

    t0 = time.time()
    model.optimize()
    comp_time = time.time() - t0

    if model.SolCount == 0:
        return None
    return dict(x={k: x[k].X for k in x}, T={k: T[k].X for k in T},
                o={k: o[k].X for k in o}, obj=model.ObjVal, time=comp_time,
                status=model.Status, gap=model.MIPGap)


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


def route_table(sol, routes, c, t, s, e, l):
    rows = []
    for v, route in routes.items():
        cum_dist = 0.0
        for k, node in enumerate(route):
            if k > 0:
                cum_dist += c[route[k - 1], node]
            if k == len(route) - 1:
                prev = route[k - 1]
                start = sol["T"][prev, v] + s[prev] + t[prev, 0]
            else:
                start = sol["T"][node, v]
            rows.append(dict(Vehicle=v + 1, Node=node, ServiceStart=round(start, 2),
                              CumDist=round(cum_dist, 2)))
    return pd.DataFrame(rows)


def recourse_table(sol, routes, c, R, p, Q, months):
    rows = []
    for v, route in routes.items():
        dist = sum(c[route[k], route[k + 1]] for k in range(len(route) - 1))
        for k, month in enumerate(months):
            short = sol["o"][v, k]
            if dist > R[k] + short + 1e-5:
                raise ValueError(f"Range violation: vehicle {v + 1}, month {month}")
            rows.append(dict(Vehicle=v + 1, Month=month, Range=round(R[k], 2),
                              Distance=round(dist, 2), Shortfall=round(short, 2),
                              Penalty_cost=round(Q * short, 2),
                              Expected_penalty=round(p[k] * Q * short, 4)))
    return pd.DataFrame(rows)


def plot_solution(name, xy, routes, filename):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10.colors
    for v, r in routes.items():
        pts = xy[r]
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=colors[v % 10], lw=1.8, ms=5, label=f"Vehicle {v + 1}")
        for k in range(len(r) - 1):
            ax.annotate("", xy=pts[k + 1], xytext=pts[k],
                        arrowprops=dict(arrowstyle="->", color=colors[v % 10], lw=1.5))
    for i, (px, py) in enumerate(xy):
        if i == 0:
            continue
        ax.annotate(str(i), (px, py), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.scatter(*xy[0], marker="s", s=140, c="black", zorder=5, label="Depot (0)")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(name)
    ax.legend(); ax.grid(alpha=0.3); ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(filename, dpi=200); plt.close(fig)
    print(f"Plot saved to {filename}")


def main():
    geo, rng = read_data(GEO_FILE, RANGE_FILE)
    n_nodes, xy, c, t, e, l, s = build_parameters(geo)
    R = rng["RANGE"].to_numpy(float)
    months = rng["MONTH"].tolist()
    p = np.full(len(R), 1 / len(R))

    summary = []
    for Q in PENALTIES_Q:
        print("#" * 90)
        print(f"Running: Part 3d, Q = {Q}, with time windows")
        sol = solve_vrp_3d(c, t, e, l, s, R, p, Q, N_VEHICLES, verbose=False)
        if sol is None:
            print("INFEASIBLE")
            summary.append(dict(Q=Q, Status="INFEASIBLE"))
            continue

        routes = extract_routes(sol, n_nodes, N_VEHICLES)
        df = route_table(sol, routes, c, t, s, e, l)
        rec = recourse_table(sol, routes, c, R, p, Q, months)
        status = "OPTIMAL" if sol["status"] == GRB.OPTIMAL else "TIME LIMIT"

        distance = sum(c[r[k], r[k + 1]] for r in routes.values() for k in range(len(r) - 1))
        total_shortfall = sum(sol["o"].values())
        expected_shortfall = sum(p[k] * sol["o"][v, k] for v, k in sol["o"])
        expected_penalty = Q * expected_shortfall
        if not np.isclose(distance + expected_penalty, sol["obj"], atol=1e-4):
            raise ValueError("Extracted costs do not match the Gurobi objective.")

        print(f"Status: {status} | Distance: {distance:.2f} | Vehicles used: {len(routes)} "
              f"(fleet {N_VEHICLES}) | Comp. time: {sol['time']:.2f} s | Gap: {100*sol['gap']:.2f}%")
        print(f"Total shortfall over all scenarios: {total_shortfall:.2f} | Expected shortfall: "
              f"{expected_shortfall:.4f} | Expected penalty: {expected_penalty:.2f} | Objective: {sol['obj']:.2f}")
        for v, r in routes.items():
            dist = sum(c[r[k], r[k + 1]] for k in range(len(r) - 1))
            print(f"  Vehicle {v + 1}: {' -> '.join(map(str, r))}   (distance {dist:.2f})")
        print()
        print(df.to_string(index=False))

        fn = f"Q{Q}"
        df.to_csv(f"part3d_results_{fn}.csv", index=False)
        rec.to_csv(f"part3d_recourse_{fn}.csv", index=False)
        plot_solution(f"Part 3d - Q = {Q}, with time windows (distance {distance:.2f})",
                       xy, routes, f"part3d_plot_{fn}.png")

        summary.append(dict(Q=Q, Status=status, Distance=round(distance, 2),
                             Vehicles_used=len(routes), Total_shortfall=round(total_shortfall, 2),
                             Expected_shortfall=round(expected_shortfall, 4),
                             Expected_penalty=round(expected_penalty, 2),
                             Objective=round(sol["obj"], 2), Time_s=round(sol["time"], 2),
                             Gap_pct=round(100 * sol["gap"], 2)))

    print("\n" + "=" * 90)
    print("SUMMARY PART 3D")
    print("=" * 90)
    summ = pd.DataFrame(summary)
    print(summ.to_string(index=False))
    summ.to_csv("part3d_summary.csv", index=False)


if __name__ == "__main__":
    main()
