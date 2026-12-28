"""Optional physical OPF reproduction. Requires Pyomo and a local CPLEX installation.

python -m surrogates.physical --output outputs/physical --solver /path/to/cplex
Sequential one-thread jobs; current timings differ from the concurrent archive.
"""
import math
import random
from pyomo.environ import (ConcreteModel, ConstraintList, Var, Objective, minimize,
                           SolverFactory, check_optimal_termination)

def calculate_flexibility(data,rebound=[0.5,0.5],optimizeFlexibility=True,montecarlo=100,seed=42):
    
    import time
    start_time = time.time()
    
    # initialization of the model
    model = ConcreteModel()
    model.constraints = ConstraintList()

    MC = montecarlo  # Monte Carlo iterations

    #region buses
    # voltage magnitude (squared)
    model.w = Var(((n, t, m) for n in range(len(data["bus"])) for t in range(24) for m in range(MC)), 
                bounds=lambda model, n, t, m: (0.95**2, 1.05**2))
    #endregion

    #region lines
    print(" .Defining line variables...", end="")
    
    # active and reactive power
    model.pl = Var(
        ((l, t, m) for l in range(len(data["line"])) for t in range(24) for m in range(MC)), 
        bounds=lambda model, l, t, m: 
        (-data["line"][l]["maxLoading"], data["line"][l]["maxLoading"])
        )
    model.ql = Var(
        ((l, t, m) for l in range(len(data["line"])) for t in range(24) for m in range(MC)), 
        bounds=lambda model, l, t, m: 
        (-data["line"][l]["maxLoading"], data["line"][l]["maxLoading"])
        )

    # polygon approximation of power transit limit
    sidesPolygon = 24
    for side in range(sidesPolygon):
        if side*4/sidesPolygon != int(side*4/sidesPolygon):
            beta = 2 * math.pi / sidesPolygon * side
            for l in range(len(data["line"])):
                for t in range(24):
                    for m in range(MC):
                        model.constraints.add(model.pl[l, t, m] * math.cos(beta) + model.ql[l, t, m] * math.sin(beta) >= -data["line"][l]["maxLoading"])
                        model.constraints.add(model.pl[l, t, m] * math.cos(beta) + model.ql[l, t, m] * math.sin(beta) <= data["line"][l]["maxLoading"])

    # voltage drop equation
    for l in range(len(data["line"])):
        bus_from = next(k for k, v in enumerate(data["bus"]) if v["id"] == data["line"][l]["busFrom"])
        bus_to = next(k for k, v in enumerate(data["bus"]) if v["id"] == data["line"][l]["busTo"])
        R = data["line"][l]["r"]
        X = data["line"][l]["x"]
        for t in range(24):
            for m in range(MC):
                model.constraints.add(model.w[bus_from, t, m] - model.w[bus_to, t, m] == 2 * R * model.pl[l, t, m] + 2 * X * model.ql[l, t, m])
    
    print("done.")
    #endregion

    
    #region loads (with curtailment)
    print(" .Defining load variables...", end="")
    
    # active power absorbtion and curtailment
    P = [x["activePower"] for x in data["bus"]]
    Q = [x["reactivePower"] for x in data["bus"]]
    model.pload = Var(
        ((l, t, m) for l in range(len(data["bus"])) for t in range(24) for m in range(MC)), 
        bounds=(0, None))
    model.ploadcurt = Var(
        ((l, t, m) for l in range(len(data["bus"])) for t in range(24) for m in range(MC)), 
        bounds=(0, None))

    # power absorbtion of loads
    random.seed(seed)
    for l in range(len(data["bus"])):
        if MC == 1:
            Pn = 0
        else:
            Pn = max([abs(p) for p in P[l]])
        for t in range(24):
            for m in range(MC):
                PL = max(0, -P[l][t] + Pn*random.uniform(-0.05, 0.05))
                model.constraints.add(model.pload[l, t, m] == PL - model.ploadcurt[l, t, m])
    QPratio = [[(Q[l][t]/P[l][t] if P[l][t] != 0 else 0) for t in range(24)] for l in range(len(data["bus"]))]

    print("done.")
    #endregion


    #region external grid
    print(" .Defining external grid variables...", end="")

    # power variables
    maxPload = max([sum(abs(P[l][t]) for l in range(len(data["bus"]))) for t in range(24)])
    maxQload = max([sum(abs(Q[l][t]) for l in range(len(data["bus"]))) for t in range(24)])

    model.pext = Var(
        ((t, m) for t in range(24) for m in range(MC)), 
        bounds=lambda model, t, m: (-maxPload*1.5, maxPload*1.5))
    model.qext = Var(
        ((t, m) for t in range(24) for m in range(MC)), 
        bounds=lambda model, t, m: (-maxQload*1.5, maxQload*1.5))

    # voltage constraint
    grid_bus = 0
    for t in range(24):
        for m in range(MC):
            model.constraints.add(model.w[grid_bus,t,m] == 1.0**2)

    print("done.")
    #endregion

    #region flexibility units
    print(" .Defining flexibility variables...", end="")

    flexibility = [x for x in data["bus"] if x["flexibilityPresent"] ]
    
    # flexibility power variable
    model.pFlex = Var(
        ((st, t) for st in range(len(flexibility)) for t in range(24)),
        bounds=(0, None))
    
    if not optimizeFlexibility:
        for st in range(len(flexibility)):
            for t in range(24):
                model.constraints.add(model.pFlex[st, t] == flexibility[st]["flexibilityPowerProfile"][t])
    
    # loadability margin variable
    model.pLoadMargin = Var(
        ((st, t) for st in range(len(flexibility)) for t in range(24)),
        bounds=(0, None))
        
    
    
    print("done.")

    #endregion


    #region nodal balance constraints
    print(" .Defining nodal balance constraints...", end="")

    for n in range(len(data["bus"])):
        line_from = [l for l in range(len(data["line"])) if data["line"][l]["busFrom"] == data["bus"][n]["id"]]
        line_to = [l for l in range(len(data["line"])) if data["line"][l]["busTo"] == data["bus"][n]["id"]]
        load_in_bus = [n]
        grid_in_bus = 1.0 if n == 0 else 0.0
        flex_in_bus = [st for st in range(len(flexibility)) if flexibility[st]["id"] == data["bus"][n]["id"]]
        for t in range(24):
            for m in range(MC):
                model.constraints.add(
                    - sum(model.pl[l,t,m] for l in line_from) 
                    + sum(model.pl[l,t,m] for l in line_to) 
                    - sum(model.pload[l,t,m] for l in load_in_bus) 
                    + model.pext[t,m]*grid_in_bus
                    + sum(model.pFlex[st,t] for st in flex_in_bus)
                    - sum(
                        sum([model.pFlex[st,t-k-1]*rebound[k] for k in range(0,min(t,len(rebound)))])
                          for st in flex_in_bus)
                    - sum(model.pLoadMargin[st,t] for st in flex_in_bus) == 0
                )
                model.constraints.add(
                    - sum(model.ql[l,t,m] for l in line_from) 
                    + sum(model.ql[l,t,m] for l in line_to) 
                    - sum(model.pload[l,t,m] * QPratio[l][t] for l in load_in_bus) 
                    + model.qext[t,m]*grid_in_bus == 0
                )

    print("done.")
    #endregion

    #region objective function
    print(" .Defining objective function...", end="")

    model.objective = Objective(
        expr=sum(
            model.ploadcurt[l,t,m] * 1000 / MC
            for l in range(len(data["bus"]))
            for t in range(24)
            for m in range(MC)
        ) + sum(
            model.pFlex[st,t] * 1
            for st in range(len(flexibility))
            for t in range(24)
        ) + sum(
            model.pLoadMargin[st,t] * -0.1
            for st in range(len(flexibility))
            for t in range(24)
        ),
        sense=minimize
    )

    print("done.")
    #endregion

    # Solution of the model
    print(" .Solving the model...",end="")
    model_time = time.time()
    #solver = SolverFactory('appsi_highs')
    solver = SolverFactory('cplex')
    #solver.options['mipgap'] = 0.01
    solverResults=solver.solve(model, tee=False)
    execution_time = time.time() - start_time
    optimization_time = time.time() - model_time

    print("done.")


    #region results
    results={
        "executionTime[s]":execution_time,
        "optimizationTime[s]":optimization_time,
        "totalEnergyCurtailment":sum(model.ploadcurt[l,t,m].value for l in range(len(data["bus"])) for t in range(24) for m in range(MC))/MC,

        "bus":[
            {"id":data["bus"][b]["id"],
             "activePower":data["bus"][b]["activePower"],
             "reactivePower":data["bus"][b]["reactivePower"],
             "flexibilityPresent":next((True for st in range(len(flexibility)) if flexibility[st]["id"] == data["bus"][b]["id"]), False),
             "flexibilityPowerProfile":next(([model.pFlex[st,t].value for t in range(24)] for st in range(len(flexibility)) if flexibility[st]["id"] == data["bus"][b]["id"]) , []),
             "loadabilityMarginProfile":next(([model.pLoadMargin[st,t].value for t in range(24)] for st in range(len(flexibility)) if flexibility[st]["id"] == data["bus"][b]["id"]) , []),
             "curtailment": [sum([model.ploadcurt[b,t,m].value for m in range(MC)])/MC for t in range(24)],
            } for b in range(len(data["bus"]))],
        
        "line":[
            {"id":data["line"][l]["id"],
             "busFrom":data["line"][l]["busFrom"],
             "busTo":data["line"][l]["busTo"],
             "r":data["line"][l]["r"],
             "x":data["line"][l]["x"],
             "maxLoading":data["line"][l]["maxLoading"]
            } for l in range(len(data["line"]))],
    }

    return results


def main():
    global SolverFactory
    import argparse
    from contextlib import redirect_stdout
    from copy import deepcopy
    from pathlib import Path
    import time
    import pandas as pd
    from .data import read_networks, read_split
    from .results import write_json, sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solver", default="cplex", help="CPLEX executable name or full path")
    parser.add_argument("--limit", type=int, help="Quick check only; omit for all 418 test graphs")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error("Choose a new output directory")
    probe = SolverFactory("cplex", executable=args.solver)
    if not probe.available(False):
        parser.error("CPLEX executable unavailable; pass its path with --solver")
    args.output.mkdir(parents=True)
    captured = {}
    class Solver:
        def solve(self, model, **kwargs):
            solver = SolverFactoryOriginal("cplex", executable=args.solver)
            solver.options.update({"threads": 1, "randomseed": 42})
            result = solver.solve(model, **kwargs)
            if not check_optimal_termination(result):
                raise RuntimeError(f"Nonoptimal solve: {result.solver.termination_condition}")
            captured["termination"] = str(result.solver.termination_condition)
            return result
    SolverFactoryOriginal = SolverFactory
    SolverFactory = lambda name: Solver()
    try:
        networks = read_networks()
        names = read_split()["test"][:args.limit]
        rows = []
        write_json(args.output / "metadata.json", dict(
            status="running", threads=1, execution="sequential", test_graphs=names,
            solver=str(probe.executable()), solver_version=list(probe.version()),
            source_sha256=sha256(Path(__file__)),
            method="Function wall: model construction, solve, extraction, logging; excludes JSON input and output saving. FE: MC1/no rebound. Full: MC100/rebound=[.5,.5]."))
        for name in names:
            for mode in ("first_estimate", "full"):
                print(mode, name, flush=True)
                with (args.output / f"{Path(name).stem}_{mode}.log").open("w") as log, redirect_stdout(log):
                    start = time.perf_counter()
                    result = calculate_flexibility(deepcopy(networks[name]),
                        rebound=[] if mode == "first_estimate" else [.5,.5],
                        montecarlo=1 if mode == "first_estimate" else 100,
                        optimizeFlexibility=True, seed=42)
                    elapsed = time.perf_counter() - start
                write_json(args.output / f"{Path(name).stem}_{mode}.json", result)
                rows.append(dict(file=name, mode=mode, function_wall_s=elapsed,
                                 optimization_s=result["optimizationTime[s]"],
                                 execution_s=result["executionTime[s]"], status=captured["termination"]))
                pd.DataFrame(rows).to_csv(args.output / "physical.csv", index=False)
        from .results import read_json
        metadata = read_json(args.output / "metadata.json")
        write_json(args.output / "metadata.json", dict(metadata, status="complete"))
    finally:
        SolverFactory = SolverFactoryOriginal


if __name__ == "__main__":
    main()
