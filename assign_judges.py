# assign_judges_demo.py
# ------------------------------------------------------------
# ILP-based judge assignment with dummy data using PuLP (CBC).
# Rules:
# 1) ≥6 judges per project
# 2) Judge expertise must intersect project scope
# 3) Judge availability must cover project slot (M/A/Both)
# 4) If project is closed-room, only internal judges may be assigned
# 5) If project is open, it must include BOTH internal and external judges
# 6) Optional: capacity per judge (max projects they can judge)
# ------------------------------------------------------------

from dataclasses import dataclass
from typing import List, Set, Dict, Tuple
import pandas as pd
import pulp


# -----------------------------
# Data models (dummy data)
# -----------------------------
AREAS = ["biochemical", "design", "materials", "robotics", "thermo"]
MORNING, AFTERNOON, BOTH = "M", "A", "Both"

@dataclass
class Project:
    name: str
    scope: Set[str]
    slot: str  # "M" or "A"
    closed_room: bool

@dataclass
class Judge:
    name: str
    jtype: str  # "internal" or "external"
    availability: str  # "M","A","Both"
    expertise: Set[str]
    capacity: int = 5


def build_dummy_projects() -> List[Project]:
    return [
        Project("BioSensors", {"biochemical", "design"}, MORNING, False),
        Project("Microfluidics CR", {"biochemical", "materials", "thermo"}, AFTERNOON, True),
        Project("RoboArm", {"robotics", "design", "materials"}, MORNING, False),
        Project("Composite Bridge", {"materials", "design"}, AFTERNOON, False),
        Project("WindTunnel CR", {"thermo", "design"}, MORNING, True),
        Project("Autonomous Drone", {"robotics", "materials"}, AFTERNOON, False),
        Project("3D Printer", {"materials", "design", "thermo"}, MORNING, False),
        Project("BioReactor", {"biochemical", "thermo"}, AFTERNOON, False),
    ]


def build_dummy_judges() -> List[Judge]:
    # A balanced mix of internal/external, slots, and expertise
    return [
        Judge("Prof I1", "internal", BOTH, {"materials", "design", "thermo"}),
        Judge("Prof I2", "internal", MORNING, {"robotics", "materials"}),
        Judge("Prof I3", "internal", AFTERNOON, {"biochemical", "thermo"}),
        Judge("Prof I4", "internal", BOTH, {"design", "robotics"}),
        Judge("Prof I5", "internal", MORNING, {"thermo", "materials"}),
        Judge("Prof I6", "internal", AFTERNOON, {"biochemical", "materials"}),
        Judge("Prof I7", "internal", BOTH, {"biochemical", "design"}),
        Judge("Prof I8", "internal", MORNING, {"design", "materials"}),
        Judge("Prof I9", "internal", AFTERNOON, {"thermo", "design"}),
        Judge("Prof I10", "internal", BOTH, {"robotics", "materials"}),
        Judge("Prof I11", "internal", MORNING, {"biochemical", "thermo"}),
        Judge("Prof I12", "internal", AFTERNOON, {"materials", "design"}),
        Judge("Prof I13", "internal", BOTH, {"thermo", "design"}),
        Judge("Prof I14", "internal", BOTH, {"biochemical", "materials"}),
        # Externals
        Judge("Judge E1", "external", BOTH, {"robotics", "materials"}),
        Judge("Judge E2", "external", MORNING, {"design", "thermo"}),
        Judge("Judge E3", "external", AFTERNOON, {"biochemical", "design"}),
        Judge("Judge E4", "external", BOTH, {"materials", "design"}),
        Judge("Judge E5", "external", MORNING, {"robotics", "design"}),
        Judge("Judge E6", "external", AFTERNOON, {"thermo", "materials"}),
        Judge("Judge E7", "external", BOTH, {"biochemical", "thermo"}),
        Judge("Judge E8", "external", MORNING, {"materials", "design"}),
        Judge("Judge E9", "external", AFTERNOON, {"robotics", "materials"}),
        Judge("Judge E10", "external", BOTH, {"biochemical", "design", "thermo"}),
    ]


# -----------------------------
# Helpers for availability & match
# -----------------------------
def available_for_slot(j: Judge, slot: str) -> int:
    return 1 if (j.availability == BOTH or j.availability == slot) else 0

def expertise_match(j: Judge, p: Project) -> int:
    return 1 if len(j.expertise.intersection(p.scope)) > 0 else 0

def match_weight(j: Judge, p: Project) -> float:
    # Weight = size of overlap (0..3) + small bonus if "Both" availability
    overlap = len(j.expertise.intersection(p.scope))
    bonus = 0.2 if j.availability == BOTH else 0.0
    return overlap + bonus


# -----------------------------
# Optimization
# -----------------------------
def assign_judges(projects: List[Project], judges: List[Judge], min_panel: int = 6):
    P = list(range(len(projects)))
    J = list(range(len(judges)))

    # Decision variables x[j,p] ∈ {0,1}
    prob = pulp.LpProblem("JudgeAssignment", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", [(j, p) for j in J for p in P], lowBound=0, upBound=1, cat=pulp.LpBinary)

    # Objective: maximize match quality
    prob += pulp.lpSum(match_weight(judges[j], projects[p]) * x[(j, p)] for j in J for p in P)

    # Constraints

    # (1) Minimum panel size per project
    for p in P:
        prob += pulp.lpSum(x[(j, p)] for j in J) >= min_panel, f"MinPanel_p{p}"

    # (2) Expertise alignment & (3) Availability
    for j in J:
        for p in P:
            prob += x[(j, p)] <= expertise_match(judges[j], projects[p]), f"Match_j{j}_p{p}"
            prob += x[(j, p)] <= available_for_slot(judges[j], projects[p].slot), f"Avail_j{j}_p{p}"

    # (4) Capacity per judge
    for j in J:
        prob += pulp.lpSum(x[(j, p)] for p in P) <= judges[j].capacity, f"Cap_j{j}"

    # (5) Closed-room vs. mix requirement for open projects
    for p in P:
        pj = projects[p]
        internals = [j for j in J if judges[j].jtype == "internal"]
        externals = [j for j in J if judges[j].jtype == "external"]

        if pj.closed_room:
            # No externals
            prob += pulp.lpSum(x[(j, p)] for j in externals) == 0, f"ClosedRoomNoExt_p{p}"
        else:
            # Must include at least one internal and one external
            prob += pulp.lpSum(x[(j, p)] for j in internals) >= 1, f"OpenHasInternal_p{p}"
            prob += pulp.lpSum(x[(j, p)] for j in externals) >= 1, f"OpenHasExternal_p{p}"

    # Solve
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] not in ("Optimal", "Feasible"):
        raise RuntimeError(f"Solver status: {pulp.LpStatus[status]} (no feasible assignment under current constraints)")

    # Collect solution
    rows = []
    for p in P:
        pj = projects[p]
        for j in J:
            if pulp.value(x[(j, p)]) > 0.5:
                jj = judges[j]
                rows.append({
                    "project": pj.name,
                    "slot": pj.slot,
                    "closed_room": pj.closed_room,
                    "judge": jj.name,
                    "type": jj.jtype,
                    "availability": jj.availability,
                    "expertise": ", ".join(sorted(jj.expertise)),
                    "overlap": len(jj.expertise.intersection(pj.scope))
                })
    df = pd.DataFrame(rows).sort_values(["project", "type", "judge"]).reset_index(drop=True)
    return df


def main():
    projects = build_dummy_projects()
    judges = build_dummy_judges()

    df = assign_judges(projects, judges, min_panel=6)

    # Summary per project
    print("\n=== Assignment Summary ===")
    for proj in df["project"].unique():
        sub = df[df["project"] == proj]
        n = len(sub)
        n_int = (sub["type"] == "internal").sum()
        n_ext = (sub["type"] == "external").sum()
        cr = bool(sub["closed_room"].iloc[0])
        slot = sub["slot"].iloc[0]
        print(f"\nProject: {proj}  | Slot: {slot} | Closed-room: {cr} | Total judges: {n} (internal {n_int}, external {n_ext})")
        for _, r in sub.sort_values(["type", "judge"]).iterrows():
            print(f"  - {r['judge']} [{r['type']} | {r['availability']}]  overlap={r['overlap']}  expertise=({r['expertise']})")

    # Optional: write CSV
    df.to_csv("assignments_demo.csv", index=False)
    print("\nSaved assignments to assignments_demo.csv")


if __name__ == "__main__":
    main()
