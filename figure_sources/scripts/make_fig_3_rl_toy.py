"""The one source of numbers for the section 3 toy: a mouse, cheese and a cliff.

Every number in a section 3 toy figure comes from this file. Figure scripts import
it. Running it writes a plain summary (toy-numbers.md) and runs its own checks.
It draws nothing. Standard library plus numpy only.

Run (from any folder):
  PYTHONDONTWRITEBYTECODE=1 python3 whitepaper/scripts/make_fig_3_rl_toy.py [--out PATH]
Import (from a figure script in the same folder):
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import make_fig_3_rl_toy as toy

THE RULES (fixed by the author)
  Grid of 4 rows x 6 columns. A square is (row, col), row 0 at the top.
  Start (3, 0). Cheese (3, 5). Cliff (3, 1), (3, 2), (3, 3), (3, 4).
  Moves: up, right, down, left. Bumping a wall leaves the mouse in place and still
  costs the step.
  Main rules (MAIN_RULES): each step -1. Stepping onto the cheese adds +100 to that
  step's -1 (so +99) and ends the run. Stepping into the cliff scores -100 for that
  step in total and ends the run. A run also ends after 50 steps (time-out).
  Second rule set for the reward-design lesson (REWARD_DESIGN_RULES): no step cost,
  cheese +100, fall -200, same time-out.
  Third rule set for the same lesson (STEP_COST_RULES): the second set with the step
  cost of -1 put back, so only the step cost differs (fall still -200).
  No discounting: a run's points are the plain sum of its steps.
  The world is never random: a move always goes where the mouse chose. All randomness
  comes from the mouse's own policy (its random moves while it explores).

ROUTE NAMES IN THE PAPER (since 2026-12-12)
  "edge" route (row 2, right above the cliff, 7 steps, 93)  = "the short route"
  "middle" route (row 1, one row higher, 9 steps, 91)        = "the long route"
  The "safe" route along the top (row 0, 89) is no longer shown in the paper.

ONE POLICY FAMILY: route_policy(route_row, random_rate)
  In each square the preferred move follows a route along one row: below the route
  row go up, on it go right, above it go down, and in the right-hand column go down
  to the cheese. Every move gets random_rate / 4; the preferred move gets
  1 - random_rate on top. Named policies (author's decision, 2026-12-12: the trained
  mouse ends on the short route; its random moves shrink as practice goes on):
    EARLY     random_rate 1.00 (every move 25%; the route row does not matter)
    MID       short route (row 2), random_rate 0.20: halfway through practice
    LATE      short route (row 2), random_rate 0.01: after practice
    BIG_JUMP  MID, except that at EXAMPLE_SQUARE (2, 2) the preferred move is "left"
              (turn back): the "one big jump" on a few lucky runs (big_jump_policy())
  In a test the trained mouse takes its best move with no randomness (random rate 0,
  trained_example()), like the racing car (rl2/src/evaluate.py:103, deterministic=True).

ROUTES AND RANDOM MOVES (background; not taught in the paper)
  route_choice_table() and route_crossover_rates(): for a FIXED random rate, the
  short (edge) route is the best route only below about 1% random moves; above that a
  route higher up is worth more, because a random step down from the short route is
  a fall. LATE (1%) is inside the short route's band. MID (20%) already prefers the
  short route while it still explores a lot; it is a snapshot halfway through
  practice, not the best policy for its random rate. From MID, moving right along the
  short route is better than expected and moving up is slightly worse
  (advantages(MID, (2, 2))), so small steps keep it on the short route while its
  random moves shrink.

VALUES
  values(policy) solves the exact linear equations for the expected total points
  from each square. It ignores the 50-step time-out. time_out_table() measures what
  the time-out changes, exactly and by simulation; it is tiny for MID and LATE.

PUBLIC NAMES
  Grid and rules
    ROWS, COLS, START, CHEESE, CLIFF   the grid (squares are (row, col) tuples)
    SQUARES      the 19 squares where a run can be (not cliff, not cheese)
    MOVES        ("up", "right", "down", "left"); DELTA maps each to (drow, dcol)
    Rules        named tuple (step, cheese, fall, max_steps)
    MAIN_RULES, REWARD_DESIGN_RULES
    step(cell, move, rules)        -> (next_cell, points, outcome); outcome is
                                      "cheese", "fall" or None (run goes on)
    walk(moves, start, rules)      -> Run of a fixed list of moves
    Run          named tuple (cells, moves, outcome, points, steps); outcome is
                 "cheese", "fall" or "time-out"; cells include the start square
  Routes
    ROUTES       {"edge": 2, "middle": 1, "safe": 0}: name -> route row
    route_moves(route_row)         -> the moves of that route
    route_walk(name)               -> Run of that route (edge 93, middle 91, safe 89)
  Policies
    preferred_move(cell, route_row), route_policy(route_row, random_rate)
    POLICY_SETTINGS  {name: (route_row, random_rate)} for EARLY, MID, LATE
    EARLY, MID, LATE, BIG_JUMP, POLICIES ({name: policy}, all four)
    big_jump_policy()              -> BIG_JUMP (MID with "left" preferred at (2, 2))
    A policy is {square: {move: probability}} for every square in SQUARES.
  Exact numbers (time-out ignored)
    values(policy, rules)          -> {square: expected points}
    outcome_odds(policy, rules)    -> {square: {"cheese": p, "fall": q}}
    expected_steps(policy, rules)  -> {square: expected steps}
    value_grid(per_square)         -> 4 x 6 list of lists, None on cliff and cheese
  Time-out
    with_time_out(policy, rules, start) -> exact points, odds and steps with time-out
    simulate_runs(policy, n_runs, seed, rules, start) -> list of Run
    run_stats(runs)                -> share of cheese, fall, time-out; mean points, steps
    time_out_table()               -> per named policy: value with and without time-out
  The figures' worked examples (each returns a dict of plain numbers)
    route_choice_table(), route_crossover_rates()        background (see above)
    advantages(policy, cell, rules)                      the four moves' advantages
    advantage_example()                                  "expected 62, -1, 73, +10"
    softmax_step(probs, move, advantage, step_size)      one actor (policy) step
    cap_ratios(old, new), cap_range(p, cap)              the 20% cap
    learning_step_example()                              actor and critic at (2, 2)
    exploring_example()                                  EARLY and LATE sampled runs
    trained_example()                                    LATE, and the test (no random
                                                         moves): always the short route, 93
    big_jump_example()                                   MID against BIG_JUMP
    reward_design_example()                              the mouse that sits (and the
                                                         step cost put back: "step_cost_*")
    PLAIN_ROUTE_NAMES  {"edge": "the short route", "middle": "the long route"}
  Constants of the examples
    EXAMPLE_SQUARE (2, 2), EXAMPLE_MOVE "right", BIG_JUMP_MOVE "left",
    ACTOR_STEP_SIZE 0.05, CRITIC_STEP_SIZE 0.1, CAP 0.2, N_RUNS 10000, SEED 0,
    N_EXAMPLE_RUNS 6, SHORT_ROUTE_SQUARES (2, 0)-(2, 5) the short route's row,
    ROUTE_CHOICE_RATES the random rates in route_choice_table()
  Text helpers
    signed(x, digits), number(x, digits), percent(p, digits): text with the true
    minus sign MINUS (U+2212), for labels.
  Output
    run_checks()                   asserts every claim above; returns the list run
    write_summary(path)            writes toy-numbers.md
    SUMMARY_PATH                   default path of toy-numbers.md
"""

from __future__ import annotations

import argparse
import functools
import math
from pathlib import Path
import make_fig_3_rl_style as st
from typing import NamedTuple

import numpy as np

__all__ = [
    "ROWS", "COLS", "START", "CHEESE", "CLIFF", "SQUARES", "MOVES", "DELTA",
    "Rules", "MAIN_RULES", "REWARD_DESIGN_RULES", "step", "walk", "Run",
    "ROUTES", "route_moves", "route_walk",
    "preferred_move", "route_policy", "POLICY_SETTINGS",
    "EARLY", "MID", "LATE", "BIG_JUMP", "POLICIES", "big_jump_policy", "trained_example",
    "SHORT_ROUTE_SQUARES", "BIG_JUMP_MOVE", "LUCKY_TURN_BACK_MOVES",
    "values", "outcome_odds", "expected_steps", "value_grid",
    "with_time_out", "simulate_runs", "run_stats", "time_out_table",
    "route_choice_table", "route_crossover_rates",
    "advantages", "advantage_example", "softmax_step", "cap_ratios", "cap_range",
    "learning_step_example", "exploring_example", "big_jump_example",
    "reward_design_example", "STEP_COST_RULES", "PLAIN_ROUTE_NAMES",
    "EXAMPLE_SQUARE", "EXAMPLE_MOVE", "ACTOR_STEP_SIZE", "CRITIC_STEP_SIZE", "CAP",
    "N_RUNS", "SEED", "N_EXAMPLE_RUNS", "ROUTE_CHOICE_RATES", "MINUS",
    "signed", "number", "percent", "run_checks", "write_summary", "SUMMARY_PATH",
]

SUMMARY_PATH = st.output_dir() / "toy-numbers.md"

# ---------------------------------------------------------------- grid and rules
ROWS, COLS = 4, 6
START = (3, 0)
CHEESE = (3, 5)
CLIFF = ((3, 1), (3, 2), (3, 3), (3, 4))
MOVES = ("up", "right", "down", "left")
DELTA = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
SQUARES = tuple((r, c) for r in range(ROWS) for c in range(COLS)
                if (r, c) not in CLIFF and (r, c) != CHEESE)
_INDEX = {s: i for i, s in enumerate(SQUARES)}


class Rules(NamedTuple):
    step: float      # points for every step
    cheese: float    # added to the step's points when the mouse steps onto the cheese
    fall: float      # total points for a step into the cliff (replaces the step cost)
    max_steps: int   # a run ends after this many steps (time-out)


MAIN_RULES = Rules(step=-1, cheese=100, fall=-100, max_steps=50)
REWARD_DESIGN_RULES = Rules(step=0, cheese=100, fall=-200, max_steps=50)
STEP_COST_RULES = Rules(step=-1, cheese=100, fall=-200, max_steps=50)


@functools.lru_cache(maxsize=None)
def step(cell, move, rules=MAIN_RULES):
    """One step. Returns (next_cell, points, outcome); outcome "cheese", "fall" or None."""
    dr, dc = DELTA[move]
    nxt = (cell[0] + dr, cell[1] + dc)
    if not (0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS):
        nxt = cell                                   # wall bump: stay, still pay the step
    if nxt in CLIFF:
        return nxt, rules.fall, "fall"
    if nxt == CHEESE:
        return nxt, rules.step + rules.cheese, "cheese"
    return nxt, rules.step, None


class Run(NamedTuple):
    cells: tuple     # squares visited, start first (a wall bump repeats a square)
    moves: tuple     # moves taken
    outcome: str     # "cheese", "fall" or "time-out"
    points: float    # total points of the run
    steps: int       # number of steps taken


def walk(moves, start=START, rules=MAIN_RULES):
    """Play a fixed list of moves from `start`. Stops when the run ends."""
    cell, cells, taken, points, outcome = start, [start], [], 0, "time-out"
    for move in moves:
        if len(taken) == rules.max_steps:
            break
        cell, pts, end = step(cell, move, rules)
        cells.append(cell)
        taken.append(move)
        points += pts
        if end:
            outcome = end
            break
    return Run(tuple(cells), tuple(taken), outcome, points, len(taken))


# ---------------------------------------------------------------- routes
ROUTES = {"edge": 2, "middle": 1, "safe": 0}
PLAIN_ROUTE_NAMES = {"edge": "the short route", "middle": "the long route"}   # the paper's words


def route_moves(route_row):
    """Up to the route row, right 5, down to the cheese."""
    climb = START[0] - route_row
    return ("up",) * climb + ("right",) * (COLS - 1) + ("down",) * climb


def route_walk(name):
    """Run of the named route under the main rules."""
    return walk(route_moves(ROUTES[name]))


# ---------------------------------------------------------------- policies
def preferred_move(cell, route_row):
    r, c = cell
    if c == COLS - 1:
        return "down"
    if r > route_row:
        return "up"
    if r < route_row:
        return "down"
    return "right"


def route_policy(route_row, random_rate):
    """{square: {move: probability}}: random_rate/4 each, preferred gets 1 - random_rate more."""
    return {s: {a: random_rate / 4 + (1 - random_rate) * (a == preferred_move(s, route_row))
                for a in MOVES}
            for s in SQUARES}


POLICY_SETTINGS = {
    "EARLY": (ROUTES["edge"], 1.00),
    "MID": (ROUTES["edge"], 0.20),
    "LATE": (ROUTES["edge"], 0.01),
}
EXAMPLE_SQUARE = (2, 2)       # on the short route, right above the cliff
BIG_JUMP_MOVE = "left"        # the move one big jump makes likely there: turn back


def big_jump_policy():
    """MID, except that at EXAMPLE_SQUARE the preferred move is BIG_JUMP_MOVE (turn back).

    The "one big jump" after a few lucky runs that turned back there and still did well:
    the turn-back move goes from MID's random share to MID's preferred share.
    """
    row, rate = POLICY_SETTINGS["MID"]
    pol = route_policy(row, rate)
    pol[EXAMPLE_SQUARE] = {a: rate / 4 + (1 - rate) * (a == BIG_JUMP_MOVE) for a in MOVES}
    return pol


POLICIES = {name: route_policy(*rr) for name, rr in POLICY_SETTINGS.items()}
POLICIES["BIG_JUMP"] = big_jump_policy()
EARLY, MID, LATE, BIG_JUMP = (POLICIES[k] for k in ("EARLY", "MID", "LATE", "BIG_JUMP"))
SHORT_ROUTE_SQUARES = tuple((ROUTES["edge"], c) for c in range(COLS))   # the short route's row


# ---------------------------------------------------------------- exact numbers
def _chain(policy, rules):
    """Transition matrix among SQUARES and per-square expected one-step quantities."""
    n = len(SQUARES)
    P = np.zeros((n, n))
    pts, cheese, fall = np.zeros(n), np.zeros(n), np.zeros(n)
    for s in SQUARES:
        i = _INDEX[s]
        for a, p in policy[s].items():
            nxt, r, end = step(s, a, rules)
            pts[i] += p * r
            cheese[i] += p * (end == "cheese")
            fall[i] += p * (end == "fall")
            if end is None:
                P[i, _INDEX[nxt]] += p
    return P, pts, cheese, fall


def _solve(P, b):
    x = np.linalg.solve(np.eye(len(b)) - P, b)
    return {s: float(x[_INDEX[s]]) for s in SQUARES}


def values(policy, rules=MAIN_RULES):
    """Exact expected total points from each square (time-out ignored)."""
    P, pts, _, _ = _chain(policy, rules)
    return _solve(P, pts)


def outcome_odds(policy, rules=MAIN_RULES):
    """Exact chance of ending at the cheese or in the cliff from each square (no time-out)."""
    P, _, cheese, fall = _chain(policy, rules)
    pc, pf = _solve(P, cheese), _solve(P, fall)
    return {s: {"cheese": pc[s], "fall": pf[s]} for s in SQUARES}


def expected_steps(policy, rules=MAIN_RULES):
    """Exact expected number of steps until the run ends, from each square (no time-out)."""
    P, _, _, _ = _chain(policy, rules)
    return _solve(P, np.ones(len(SQUARES)))


def value_grid(per_square):
    """4 x 6 list of lists for a heat map; None on the cliff and the cheese."""
    return [[per_square.get((r, c)) for c in range(COLS)] for r in range(ROWS)]


def with_time_out(policy, rules=MAIN_RULES, start=START):
    """Exact expected points, odds and steps from `start` when a run ends after max_steps."""
    P, pts, cheese, fall = _chain(policy, rules)
    n = len(SQUARES)
    v, pc, pf, t = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(rules.max_steps):          # k steps left: x_k = one step + P x_{k-1}
        v, pc, pf, t = pts + P @ v, cheese + P @ pc, fall + P @ pf, 1 + P @ t
    i = _INDEX[start]
    return {"points": float(v[i]), "cheese": float(pc[i]), "fall": float(pf[i]),
            "time-out": float(1 - pc[i] - pf[i]), "steps": float(t[i])}


# ---------------------------------------------------------------- sampled runs
N_RUNS = 10_000
SEED = 0
N_EXAMPLE_RUNS = 6


def simulate_runs(policy, n_runs=N_RUNS, seed=SEED, rules=MAIN_RULES, start=START):
    """Sample runs with the time-out. One uniform number per step, from a fixed seed."""
    u = np.random.default_rng(seed).random((n_runs, rules.max_steps)).tolist()
    cum = {s: np.cumsum([policy[s][a] for a in MOVES]).tolist() for s in SQUARES}
    runs = []
    for row in u:
        cell, cells, taken, points, outcome = start, [start], [], 0, "time-out"
        for x in row:
            c, j = cum[cell], 0
            while j < 3 and x >= c[j]:
                j += 1
            cell, pts, end = step(cell, MOVES[j], rules)
            cells.append(cell)
            taken.append(MOVES[j])
            points += pts
            if end:
                outcome = end
                break
        runs.append(Run(tuple(cells), tuple(taken), outcome, points, len(taken)))
    return runs


@functools.lru_cache(maxsize=None)
def _named_runs(name, n_runs=N_RUNS, seed=SEED):
    return tuple(simulate_runs(POLICIES[name], n_runs, seed))


def run_stats(runs):
    """Share of runs at the cheese, in the cliff, timed out; mean points and steps."""
    n = len(runs)
    pts = np.array([r.points for r in runs], dtype=float)
    share = {k: sum(r.outcome == k for r in runs) / n for k in ("cheese", "fall", "time-out")}
    return {"runs": n, **share, "points": float(pts.mean()),
            "points_se": float(pts.std(ddof=1) / math.sqrt(n)),
            "steps": float(np.mean([r.steps for r in runs]))}


def time_out_table():
    """Per named policy: start value without time-out, exact with it, and simulated."""
    out = {}
    for name, pol in POLICIES.items():
        sim = run_stats(_named_runs(name))
        exact = with_time_out(pol)
        no_limit = values(pol)[START]
        out[name] = {"no_time_out": no_limit, "with_time_out": exact["points"],
                     "change": exact["points"] - no_limit,
                     "time_out_share": exact["time-out"],
                     "simulated": sim["points"], "simulated_se": sim["points_se"],
                     "simulated_change": sim["points"] - no_limit}
    return out


# ---------------------------------------------------------------- why the middle route
ROUTE_CHOICE_RATES = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)


def route_choice_table(rates=ROUTE_CHOICE_RATES):
    """Value from the start for each route at each random rate: {rate: {route: value}}."""
    return {q: {name: values(route_policy(row, q))[START] for name, row in ROUTES.items()}
            for q in rates}


def route_crossover_rates():
    """Random rates where the best route changes (bisection on the start values):
    "edge_to_middle": below it the edge route beats the middle route;
    "middle_to_safe": above it the safe route beats the middle route."""
    def crossing(shorter, longer, lo, hi):
        def gap(q):
            return values(route_policy(ROUTES[shorter], q))[START] - \
                values(route_policy(ROUTES[longer], q))[START]
        assert gap(lo) > 0 > gap(hi)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
        return (lo + hi) / 2
    return {"edge_to_middle": crossing("edge", "middle", 0.0, 0.35),
            "middle_to_safe": crossing("middle", "safe", 0.05, 0.5)}


def trained_example():
    """The trained mouse: LATE in practice, and in a test with no random moves.

    "late": LATE from the start, exact (time-out ignored; it changes nothing here):
            value, cheese and fall shares, and its preferred / other move chances.
    "test": the short route with random rate 0, i.e. the best move every time:
            route_walk("edge"), 7 moves, 93 points, always at the cheese.
    "short_beats_long_at_late": at LATE's random rate the short route is worth more
            than the long route (true below about 1%, route_crossover_rates()).
    """
    row, rate = POLICY_SETTINGS["LATE"]
    odds = outcome_odds(LATE)[START]
    test = walk(route_moves(row))
    return {"late_rate": rate, "late_value": values(LATE)[START],
            "late_cheese": odds["cheese"], "late_fall": odds["fall"],
            "late_preferred": 1 - rate + rate / 4, "late_other": rate / 4,
            "test_points": test.points, "test_steps": test.steps, "test_outcome": test.outcome,
            "short_beats_long_at_late": values(route_policy(ROUTES["edge"], rate))[START] >
            values(route_policy(ROUTES["middle"], rate))[START]}


# ---------------------------------------------------------------- advantage
EXAMPLE_MOVE = "right"        # along the short route


def advantages(policy, cell, rules=MAIN_RULES):
    """Advantage of each move at `cell`: step points + value where it lands - value here."""
    v = values(policy, rules)
    out = {}
    for a in MOVES:
        nxt, pts, end = step(cell, a, rules)
        out[a] = pts + (v[nxt] if end is None else 0.0) - v[cell]
    return out


def advantage_example():
    """MID, mouse on (2, 2), moves right to (2, 3): expected 62, step -1, lands on 73, so +10."""
    v = values(MID)
    nxt, pts, _ = step(EXAMPLE_SQUARE, EXAMPLE_MOVE)
    adv = advantages(MID, EXAMPLE_SQUARE)
    probs = MID[EXAMPLE_SQUARE]
    return {"square": EXAMPLE_SQUARE, "move": EXAMPLE_MOVE, "lands_on": nxt,
            "value_here": v[EXAMPLE_SQUARE], "step_points": pts, "value_there": v[nxt],
            "advantage": adv[EXAMPLE_MOVE], "all_advantages": adv, "probabilities": probs,
            "lands_on_by_move": {a: step(EXAMPLE_SQUARE, a)[0] for a in MOVES},
            "weighted_mean": sum(probs[a] * adv[a] for a in MOVES)}


# ---------------------------------------------------------------- learning step
ACTOR_STEP_SIZE = 0.05
CRITIC_STEP_SIZE = 0.1
CAP = 0.2


def softmax_step(probs, move, advantage, step_size):
    """One policy-gradient step on a softmax table at one square.

    The preferences start as log(probs). After `move` scores `advantage`, each
    preference h_b changes by step_size * advantage * (1[b == move] - probs[b]),
    the gradient of log(prob of move). Returns the new {move: probability}.
    """
    h = {b: math.log(probs[b]) + step_size * advantage * ((b == move) - probs[b])
         for b in MOVES}
    top = max(h.values())
    z = sum(math.exp(x - top) for x in h.values())
    return {b: math.exp(h[b] - top) / z for b in MOVES}


def cap_ratios(old, new):
    """new / old for each move."""
    return {b: new[b] / old[b] for b in MOVES}


def cap_range(p, cap=CAP):
    """Lowest and highest a move at probability p may reach in one capped round."""
    return p * (1 - cap), p * (1 + cap)


def _inside_cap(old, new, cap=CAP):
    return all(1 - cap - 1e-12 <= r <= 1 + cap + 1e-12 for r in cap_ratios(old, new).values())


def _bisect_step(f, target, lo=0.0, hi=1.0):
    """Step size where increasing f(step) reaches target."""
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def learning_step_example(step_size=ACTOR_STEP_SIZE, critic_step=CRITIC_STEP_SIZE):
    """One actor step and one critic step at (2, 2) under MID, after "right" with advantage +10.

    The figure uses the step at the largest step size that keeps every move inside the
    20% cap ("new_probabilities_at_cap": right 85% -> 88%, each other move 5% -> 4%).
    The critic moves CRITIC_STEP_SIZE (a tenth) of the way toward -1 + 73 = 72: 62 -> 63.
    """
    ex = advantage_example()
    old = ex["probabilities"]
    adv = ex["advantage"]
    new = softmax_step(old, EXAMPLE_MOVE, adv, step_size)
    ratios = cap_ratios(old, new)

    def worst_after(a):          # largest distance of any ratio from 1
        r = cap_ratios(old, softmax_step(old, EXAMPLE_MOVE, adv, a)).values()
        return max(abs(x - 1) for x in r)

    largest_in_cap = _bisect_step(worst_after, CAP)
    target = ex["step_points"] + ex["value_there"]
    v_old = ex["value_here"]
    return {
        "actor_step_size": step_size, "advantage": adv,
        "old_probabilities": old, "new_probabilities": new, "ratios": ratios,
        "inside_cap": _inside_cap(old, new),
        "largest_step_size_inside_cap": largest_in_cap,
        "new_probabilities_at_cap": softmax_step(old, EXAMPLE_MOVE, adv, largest_in_cap),
        "critic_step_size": critic_step, "critic_old": v_old, "critic_target": target,
        "critic_surprise": target - v_old,
        "critic_new": v_old + critic_step * (target - v_old),
    }


# ---------------------------------------------------------------- exploring
def exploring_example(n_examples=N_EXAMPLE_RUNS):
    """EARLY and LATE from the start, with time-out: rates from N_RUNS runs (seed SEED),
    exact rates for comparison, and the FIRST n_examples runs of the same seed."""
    out = {}
    for name in ("EARLY", "LATE"):
        runs = _named_runs(name)
        out[name] = {"stats": run_stats(runs), "exact": with_time_out(POLICIES[name]),
                     "examples": list(runs[:n_examples])}
    return out


# ---------------------------------------------------------------- big jump
LUCKY_TURN_BACK_MOVES = ("up", "right", "right", "left", "right", "right", "right", "right",
                         "down")   # turns back once at (2, 2), then every move goes to plan


def big_jump_example():
    """MID against BIG_JUMP from the start, with the 50-step time-out (exact), and the cap.

    The story: in one batch a few runs turned back at (2, 2) and still did well by chance
    (lucky_run: turn back once, then no random move: 91 points, far above MID's average).
    One big jump makes "left" at (2, 2) MID's preferred share (85%); the mouse then walks
    back and forth next to the cliff until a random move takes it over the edge.
    PPO's 20% cap lets "left" go only from 5% to 6% in one round.
    Shares ("cheese", "fall", "time-out") and "points" are with the time-out.
    """
    out = {}
    for name in ("MID", "BIG_JUMP"):
        pol = POLICIES[name]
        out[name] = {**with_time_out(pol), "value_no_time_out": values(pol)[START],
                     "turn_back_move": pol[EXAMPLE_SQUARE][BIG_JUMP_MOVE],
                     "route_move": pol[EXAMPLE_SQUARE][EXAMPLE_MOVE]}
    p_mid = MID[EXAMPLE_SQUARE][BIG_JUMP_MOVE]
    p_jump = BIG_JUMP[EXAMPLE_SQUARE][BIG_JUMP_MOVE]
    out["square"] = EXAMPLE_SQUARE
    out["turn_back_mid"] = p_mid
    out["turn_back_jump"] = p_jump
    out["turn_back_cap_high"] = cap_range(p_mid)[1]
    out["jump_ratio"] = p_jump / p_mid
    out["capped_rounds_needed"] = math.ceil(math.log(p_jump / p_mid) / math.log(1 + CAP))
    out["worked_cap"] = {"from": 0.5, "low": cap_range(0.5)[0], "high": cap_range(0.5)[1]}
    lucky = walk(LUCKY_TURN_BACK_MOVES)
    out["lucky_run"] = lucky
    return out


# ---------------------------------------------------------------- reward design
def reward_design_example(p_cheese=0.6):
    """Try or sit, under the second rule set and under the main rules.

    Second rules: no step cost, so when the fall comes does not matter.
    Main rules, assumption: the mouse tries the edge route (93 points if it gets
    there). A fall is equally likely from each of the 4 edge squares (2, 1)-(2, 4),
    after 2, 3, 4 or 5 ordinary steps, so it scores -102 to -105 (mean -103.5).
    Sitting means staying away from the cliff until the time-out.
    Third rules (STEP_COST_RULES: -1 a step, fall -200): the same assumption, so a fall
    scores -202 to -205 (mean -203.5), success +93, sitting -50. Keys "step_cost_*".
    """
    r2, r1, r3 = REWARD_DESIGN_RULES, MAIN_RULES, STEP_COST_RULES
    try2 = p_cheese * (r2.step + r2.cheese) + (1 - p_cheese) * r2.fall
    sit2 = r2.step * r2.max_steps
    break_even2 = -r2.fall / (r2.cheese - r2.fall)       # p*100 + (1-p)*fall = 0
    edge = route_walk("edge")
    fall_points = [r1.fall + r1.step * k for k in (2, 3, 4, 5)]
    fall_mean = sum(fall_points) / len(fall_points)
    try1 = p_cheese * edge.points + (1 - p_cheese) * fall_mean
    sit1 = r1.step * r1.max_steps
    # Step cost put back, fall still -200 (only the step cost differs from the second set).
    edge3 = walk(route_moves(ROUTES["edge"]), rules=r3)
    fall_points3 = [r3.fall + r3.step * k for k in (2, 3, 4, 5)]
    fall_mean3 = sum(fall_points3) / len(fall_points3)
    try3 = p_cheese * edge3.points + (1 - p_cheese) * fall_mean3
    sit3 = r3.step * r3.max_steps
    return {
        "step_cost_try": try3, "step_cost_sit": sit3,
        "step_cost_success_points": edge3.points, "step_cost_fall_points": fall_points3,
        "step_cost_fall_mean": fall_mean3,
        "step_cost_break_even": (sit3 - fall_mean3) / (edge3.points - fall_mean3),
        "p_cheese": p_cheese,
        "second_try": try2, "second_sit": sit2, "second_break_even": break_even2,
        "main_try": try1, "main_sit": sit1, "main_success_points": edge.points,
        "main_fall_points": fall_points, "main_fall_mean": fall_mean,
        "main_try_if_fall_at_first_step": p_cheese * edge.points + (1 - p_cheese) * r1.fall,
        "main_try_if_fall_from_last_edge_square":
            p_cheese * edge.points + (1 - p_cheese) * min(fall_points),
        "main_break_even": (sit1 - fall_mean) / (edge.points - fall_mean),
    }


# ---------------------------------------------------------------- text helpers
MINUS = "−"


def number(x, digits=0):
    """Number as text with the true minus sign."""
    s = f"{x:.{digits}f}"
    if s.startswith("-"):
        s = MINUS + s[1:] if float(s) != 0 else s[1:]
    return s


def signed(x, digits=0):
    """Number with an explicit + or the true minus sign."""
    s = number(x, digits)
    return s if s.startswith(MINUS) or float(s.replace(MINUS, "-")) == 0 else "+" + s


def percent(p, digits=0):
    """Probability as a percent, e.g. 0.7375 -> '74%'."""
    return number(100 * p, digits) + "%"


# ---------------------------------------------------------------- checks
def run_checks():
    """Assert every claim the figures rely on. Returns the list of checks that passed."""
    done = []

    def check(ok, what):
        assert ok, what
        done.append(what)

    for name, (pts, n) in {"edge": (93, 7), "middle": (91, 9), "safe": (89, 11)}.items():
        run = route_walk(name)
        check(run.outcome == "cheese" and run.points == pts and run.steps == n,
              f"{name} route reaches the cheese in {n} steps for {pts} points")
    check(step(START, "left") == (START, -1, None), "a wall bump stays put and costs 1")
    check(step((2, 2), "down") == ((3, 2), -100, "fall"), "a fall scores -100 in total")
    check(step((2, 5), "down") == (CHEESE, 99, "cheese"), "the cheese step scores +99")
    check(walk(("left",) * 60).steps == 50, "a run times out after 50 steps")

    for name, pol in POLICIES.items():
        check(all(abs(sum(pol[s].values()) - 1) < 1e-12 and min(pol[s].values()) > 0
                  for s in SQUARES), f"{name}: probabilities in each square sum to 1")
        v = values(pol)
        check(max(abs(v[s] - sum(p * (step(s, a)[1] + (v[step(s, a)[0]] if step(s, a)[2] is None
                                                        else 0)) for a, p in pol[s].items()))
                  for s in SQUARES) < 1e-9, f"{name}: values satisfy their equations")
    check(abs(MID[EXAMPLE_SQUARE]["right"] - 0.85) < 1e-12 and abs(MID[EXAMPLE_SQUARE]["left"] - 0.05) < 1e-12
          and EARLY[START]["up"] == 0.25,
          "MID prefers right at (2, 2) with 85% (others 5%); EARLY gives 25% to every move")
    check(all(preferred_move(s, ROUTES["edge"]) == "right" for s in SHORT_ROUTE_SQUARES[:-1]),
          "MID and LATE follow the short route: right along row 2")

    v = values(MID)
    check(round(v[EXAMPLE_SQUARE]) == 62, f"MID value at (2, 2) rounds to 62 ({v[EXAMPLE_SQUARE]:.2f})")
    check(round(v[(2, 3)]) == 73, f"MID value at (2, 3) rounds to 73 ({v[(2, 3)]:.2f})")
    check(round(v[START]) == 40, f"MID value at the start rounds to 40 ({v[START]:.2f})")
    check(all(v[SHORT_ROUTE_SQUARES[c]] < v[SHORT_ROUTE_SQUARES[c + 1]] for c in range(COLS - 1)),
          "MID: values rise along the short route toward the cheese")
    ex = advantage_example()
    check(round(ex["advantage"]) == 10, f"advantage of right at (2, 2) rounds to +10 ({ex['advantage']:.2f})")
    check(-1 + round(ex["value_there"]) - round(ex["value_here"]) == 10,
          "shown rounded: -1 + 73 - 62 = +10")
    check(abs(ex["weighted_mean"]) < 1e-9, "probability-weighted mean advantage at (2, 2) is 0")
    check(round(ex["all_advantages"]["down"]) == -162, "down from (2, 2) is a fall: -100 - 62 = -162")
    check(ex["all_advantages"]["up"] < 0 < ex["all_advantages"]["right"],
          "from MID at (2, 2), right is better than expected and up is worse")

    ls = learning_step_example()
    cap = ls["new_probabilities_at_cap"]
    check(round(100 * cap["right"]) == 88 and all(round(100 * cap[b]) == 4 for b in MOVES if b != "right"),
          f"actor step at the cap: right 85% -> 88%, each other move 5% -> 4% ({cap['right']:.4f})")
    check(abs(sum(cap.values()) - 1) < 1e-12, "actor step keeps a total of 100%")
    check(round(ls["critic_target"]) == 72 and round(ls["critic_new"]) == 63,
          f"critic step: 62 moves a tenth of the way to 72, to about 63 ({ls['critic_new']:.2f})")
    check(abs(ls["critic_surprise"] - ls["advantage"]) < 1e-12,
          "the critic's surprise equals the advantage of the move")

    vl = values(LATE)
    check(vl[START] > v[START] and all(vl[s] > v[s] for s in SQUARES),
          "LATE is worth more than MID in every square")
    for name in POLICIES:
        sim, exact = run_stats(_named_runs(name)), with_time_out(POLICIES[name])
        check(abs(sim["points"] - exact["points"]) < 4 * sim["points_se"],
              f"{name}: simulated mean points match the exact time-out value")
        for k in ("cheese", "fall", "time-out"):
            se = math.sqrt(max(exact[k] * (1 - exact[k]), 1e-12) / sim["runs"])
            check(abs(sim[k] - exact[k]) < 4 * se + 1e-9, f"{name}: simulated {k} share matches exact")
    tt = time_out_table()
    for name in ("MID", "LATE"):
        check(abs(tt[name]["change"]) < 0.05, f"{name}: the time-out changes the start value "
                                              f"by under 0.05 ({tt[name]['change']:+.4f})")

    te = trained_example()
    check(te["short_beats_long_at_late"], "at LATE's random rate (1%) the short route beats the long route")
    check(round(100 * te["late_cheese"]) == 99, f"LATE reaches the cheese in about 99 of 100 runs "
                                               f"({te['late_cheese']:.4f})")
    check(te["test_outcome"] == "cheese" and te["test_points"] == 93 and te["test_steps"] == 7,
          "in a test (no random moves) the trained mouse takes the short route: 7 moves, 93 points")
    cr = route_crossover_rates()
    check(0.005 < cr["edge_to_middle"] < 0.015, f"background: for a fixed random rate the short route is "
                                                f"best only below about 1% ({cr['edge_to_middle']:.4f})")
    check(POLICY_SETTINGS["LATE"][1] < cr["edge_to_middle"], "LATE's random rate is inside that band")

    bj = big_jump_example()
    check(round(100 * bj["MID"]["fall"]) == 26 and round(100 * bj["BIG_JUMP"]["fall"]) == 71,
          f"one big jump (turn back at (2, 2)): falls go from 26 to 71 in 100 runs "
          f"({bj['MID']['fall']:.3f}, {bj['BIG_JUMP']['fall']:.3f})")
    check(round(100 * bj["MID"]["cheese"]) == 74 and round(100 * bj["BIG_JUMP"]["cheese"]) == 25,
          f"cheese goes from 74 to 25 in 100 runs ({bj['MID']['cheese']:.3f}, {bj['BIG_JUMP']['cheese']:.3f})")
    check(bj["lucky_run"].outcome == "cheese" and bj["lucky_run"].points == 91,
          "a lucky run that turns back once at (2, 2) still scores 91")
    check(bj["lucky_run"].points > bj["MID"]["points"], "the lucky run beats MID's average by far")
    check(abs(bj["turn_back_mid"] - 0.05) < 1e-12 and abs(bj["turn_back_jump"] - 0.85) < 1e-12
          and abs(bj["turn_back_cap_high"] - 0.06) < 1e-12,
          "turn back at (2, 2): 5% under MID, at most 6% after one capped round, 85% after the jump")
    check(bj["worked_cap"]["low"] == 0.4 and abs(bj["worked_cap"]["high"] - 0.6) < 1e-12,
          "a move at 50% may go to 40%-60% in one capped round")

    rd = reward_design_example()
    check(abs(rd["second_try"] + 20) < 1e-12 and rd["second_sit"] == 0,
          "second rules: trying at 60% scores -20, sitting scores 0")
    check(abs(rd["second_break_even"] - 2 / 3) < 1e-12, "second rules: break-even is 2/3")
    check(rd["main_sit"] == -50 and 13 < rd["main_try"] < 16,
          "main rules: sitting costs -50, trying at 60% scores about +14 to +15")
    check(rd["step_cost_sit"] == -50 and round(rd["step_cost_try"]) == -26
          and rd["step_cost_try"] > rd["step_cost_sit"],
          f"step cost put back (fall still -200): sitting -50, trying at 60% about -26 "
          f"({rd['step_cost_try']:.1f}), so trying wins")
    check(0.5 < rd["step_cost_break_even"] < 0.55,
          f"step cost put back: trying pays above about 52% sure ({rd['step_cost_break_even']:.4f})")

    return done


# ---------------------------------------------------------------- summary
def _grid_md(per_square, digits=1, fmt=None):
    fmt = fmt or (lambda x: number(x, digits))
    head = "| row \\ col | " + " | ".join(str(c) for c in range(COLS)) + " |"
    lines = [head, "|" + "---|" * (COLS + 1)]
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            s = (r, c)
            cells.append("cliff" if s in CLIFF else "cheese" if s == CHEESE else fmt(per_square[s]))
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


_ARROW = {"up": "↑", "right": "→", "down": "↓", "left": "←"}


def _run_md(run):
    path = " ".join(f"{r}{c}" for r, c in run.cells)
    unit = "step" if run.steps == 1 else "steps"
    return f"{run.outcome}, {run.steps} {unit}, {signed(run.points)} points: {path}"


def write_summary(path=SUMMARY_PATH):
    checks = run_checks()
    L = []
    add = L.append
    add("# Toy numbers: mouse, cheese, cliff\n")
    add("Made by `whitepaper/scripts/make_fig_3_rl_toy.py` (run it to rebuild this page and its "
        "checks). Import the script; never type these numbers by hand. Squares are (row, col), "
        "row 0 at the top. In run paths a square is written as two digits, e.g. `30` = (3, 0).\n")

    add("## Rules (`MAIN_RULES`, `REWARD_DESIGN_RULES`, `step`)\n")
    add("Grid 4 × 6. Start (3, 0), cheese (3, 5), cliff (3, 1)–(3, 4). Main rules: each step −1; "
        "the cheese step +99 (−1 + 100) and the run ends; a fall −100 in total and the run ends; "
        "time-out after 50 steps; no discounting. Second rules (reward design): no step cost, "
        "cheese +100, fall −200, same time-out.\n")

    add("## 1. Routes (`route_walk(name)`)\n")
    add("| route | moves | steps | points |\n|---|---|---|---|")
    for name in ROUTES:
        run = route_walk(name)
        climb = START[0] - ROUTES[name]
        add(f"| {name} | up {climb}, right 5, down {climb} | {run.steps} | {signed(run.points)} |")
    add("")

    add("## 2. Policies (`route_policy`, `EARLY`, `MID`, `LATE`, `BIG_JUMP`)\n")
    add("| name | route row | random rate | preferred move | each other move |\n|---|---|---|---|---|")
    for name, (row, q) in POLICY_SETTINGS.items():
        pref = 1 - q + q / 4
        add(f"| {name} | {row if q < 1 else 'any'} | {q:.2f} | {percent(pref, 2)} | {percent(q / 4, 2)} |")
    add(f"\nBIG_JUMP = MID except at {EXAMPLE_SQUARE}, where the preferred move is "
        f"\"{BIG_JUMP_MOVE}\" (turn back).\n")
    add("\nPreferred move in each square (`preferred_move`), short route (MID, LATE):\n")
    add(_grid_md({s: _ARROW[preferred_move(s, ROUTES['edge'])] for s in SQUARES}, fmt=str))
    te = trained_example()
    add(f"\nThe trained mouse (`trained_example`): LATE reaches the cheese in "
        f"{percent(te['late_cheese'], 1)} of runs (falls {percent(te['late_fall'], 1)}), worth "
        f"{number(te['late_value'], 1)} from the start. In a test, with no random moves, it takes "
        f"the short route every time: {te['test_steps']} moves, {signed(te['test_points'])} points.\n")
    add("Background (`route_choice_table`, `route_crossover_rates`): value from the start of each "
        "route policy, by a FIXED random rate.\n")
    table = route_choice_table()
    add("| random rate | edge (short) | middle (long) | safe (top) | best |\n|---|---|---|---|---|")
    for q, row in table.items():
        add(f"| {q:.2f} | {number(row['edge'], 1)} | {number(row['middle'], 1)} | "
            f"{number(row['safe'], 1)} | {max(row, key=row.get)} |")
    cr = route_crossover_rates()
    add(f"\nFor a fixed random rate the short route is best only below "
        f"{percent(cr['edge_to_middle'], 1)} random moves; LATE ({percent(POLICY_SETTINGS['LATE'][1])}) "
        f"is in that band. MID ({percent(POLICY_SETTINGS['MID'][1])}) is a halfway snapshot that "
        f"already prefers the short route; it is not the best policy for its random rate.\n")

    add("## 3. Values (`values(policy)`, exact, time-out ignored; `value_grid` for heat maps)\n")
    for name in ("MID", "LATE", "EARLY", "BIG_JUMP"):
        add(f"**{name}**\n")
        add(_grid_md(values(POLICIES[name])))
        add("")
    add("Time-out check (`time_out_table`): value from the start without the time-out, "
        f"exactly with it (`with_time_out`), and from {N_RUNS:,} simulated runs (seed {SEED}).\n")
    add("| policy | no time-out | with time-out (exact) | change | runs that time out | "
        "simulated (± 1 s.e.) |\n|---|---|---|---|---|---|")
    for name, row in time_out_table().items():
        add(f"| {name} | {number(row['no_time_out'], 2)} | {number(row['with_time_out'], 2)} | "
            f"{signed(row['change'], 3)} | {percent(row['time_out_share'], 2)} | "
            f"{number(row['simulated'], 2)} ± {row['simulated_se']:.2f} |")
    add("")

    ex = advantage_example()
    add("## 4. Advantage (`advantage_example`, `advantages`)\n")
    add(f"MID, mouse on {ex['square']}, moves {ex['move']} to {ex['lands_on']}: expected "
        f"{number(ex['value_here'], 1)}, "
        f"step {signed(ex['step_points'])}, lands on {number(ex['value_there'], 1)}, so advantage "
        f"{signed(ex['advantage'], 2)} (shown as {signed(ex['advantage'])}).\n")
    add("| move | lands on | probability | advantage |\n|---|---|---|---|")
    for a in MOVES:
        add(f"| {a} | {ex['lands_on_by_move'][a]} | {percent(ex['probabilities'][a], 2)} | "
            f"{signed(ex['all_advantages'][a], 2)} |")
    add(f"\nProbability-weighted average of the four: {ex['weighted_mean']:.1e} (zero, as it "
        f"must be).\n")

    ls = learning_step_example()
    add("## 5. One learning step at (2, 2) (`learning_step_example`, `softmax_step`)\n")
    add(f"Actor: softmax table, preferences start at log(probabilities); after "
        f"{EXAMPLE_MOVE} with advantage "
        f"{signed(ls['advantage'], 2)}, step size {ls['actor_step_size']}.\n")
    add("| move | before | after | after / before |\n|---|---|---|---|")
    for a in MOVES:
        add(f"| {a} | {percent(ls['old_probabilities'][a], 2)} | "
            f"{percent(ls['new_probabilities'][a], 2)} | {ls['ratios'][a]:.3f} |")
    lo = min(ls["ratios"].values())
    add(f"\nInside a 20% cap (0.8 to 1.2 for every move)? **{'yes' if ls['inside_cap'] else 'no'}**. "
        f"{EXAMPLE_MOVE} rises ×{ls['ratios'][EXAMPLE_MOVE]:.3f}; each other move falls to ×{lo:.3f}"
        f"{' (under the 0.8 floor)' if lo < 0.8 else ''}. PPO itself clips only the ratio "
        f"of the move taken. Largest step size that keeps every move inside the cap (used in "
        f"the figure): {ls['largest_step_size_inside_cap']:.4f}, which takes {EXAMPLE_MOVE} to "
        f"{percent(ls['new_probabilities_at_cap'][EXAMPLE_MOVE], 2)} and each other move to "
        f"{percent(ls['new_probabilities_at_cap']['up'], 2)}.\n")
    add(f"Critic: V(2, 2) = {number(ls['critic_old'], 2)} moves toward the target "
        f"{signed(ex['step_points'])} + {number(ex['value_there'], 2)} = "
        f"{number(ls['critic_target'], 2)} with step size {ls['critic_step_size']}: new value "
        f"{number(ls['critic_new'], 2)}. Its surprise ({number(ls['critic_surprise'], 2)}) is "
        f"the advantage.\n")

    add("## 6. Sampled runs (`exploring_example`, `simulate_runs`, `run_stats`)\n")
    ee = exploring_example()
    add(f"{N_RUNS:,} runs each from the start, with the 50-step time-out, seed {SEED}. "
        f"Exact shares (`with_time_out`) in brackets.\n")
    add("| policy | cheese | fall | time-out | mean points | mean steps |\n|---|---|---|---|---|---|")
    for name, e in ee.items():
        s, x = e["stats"], e["exact"]
        add(f"| {name} | {percent(s['cheese'], 1)} ({percent(x['cheese'], 1)}) | "
            f"{percent(s['fall'], 1)} ({percent(x['fall'], 1)}) | "
            f"{percent(s['time-out'], 1)} ({percent(x['time-out'], 1)}) | "
            f"{number(s['points'], 1)} ({number(x['points'], 1)}) | "
            f"{number(s['steps'], 1)} ({number(x['steps'], 1)}) |")
    add(f"\nExample runs: the FIRST {N_EXAMPLE_RUNS} runs of seed {SEED} for each policy, not "
        f"picked by hand. Path squares include the start; a repeated square is a wall bump.\n")
    for name, e in ee.items():
        lens = [r.steps for r in e["examples"]]
        add(f"**{name}** (lengths {', '.join(map(str, lens))} steps; longest {max(lens)})\n")
        for i, run in enumerate(e["examples"], 1):
            add(f"{i}. {_run_md(run)}")
        add("")

    bj = big_jump_example()
    add("## 7. Big jump vs small steps (`big_jump_example`)\n")
    add("From the start, exact, with the 50-step time-out:\n")
    add("| policy | points | cheese | fall | time-out |\n|---|---|---|---|---|")
    for name in ("MID", "BIG_JUMP"):
        b = bj[name]
        add(f"| {name} | {number(b['points'], 1)} | {percent(b['cheese'], 1)} | "
            f"{percent(b['fall'], 1)} | {percent(b['time-out'], 1)} |")
    lucky = bj["lucky_run"]
    add(f"\nA lucky run that turns back once at {bj['square']} and then makes no random move: "
        f"{lucky.steps} moves, {signed(lucky.points)} points ({_run_md(lucky)}). "
        f"Turn back ({BIG_JUMP_MOVE} at {bj['square']}): {percent(bj['turn_back_mid'], 2)} under "
        f"MID, {percent(bj['turn_back_jump'], 2)} under BIG_JUMP (×{bj['jump_ratio']:.0f} in one "
        f"jump). A 20% cap allows at most {percent(bj['turn_back_cap_high'], 2)} in one round "
        f"(×1.2); at the full ×1.2 every round it would take {bj['capped_rounds_needed']} rounds "
        f"to get there. Worked bar: a move at 50% can go to at most 60% (or at least 40%) in one "
        f"round (`cap_range(0.5)`).\n")

    rd = reward_design_example()
    add("## 8. Reward design (`reward_design_example`)\n")
    add(f"Second rules, a mouse 60% sure of the cheese: trying scores 0.6 × 100 − 0.4 × 200 = "
        f"{signed(rd['second_try'])}; staying away from the cliff until the time-out scores "
        f"{number(rd['second_sit'])}. Break-even: {rd['second_break_even']:.4f} (2/3). So it sits.\n")
    add(f"Main rules, for contrast: sitting until the time-out costs {signed(rd['main_sit'])}. "
        f"Trying with the same 60/40 odds scores {signed(rd['main_try'], 1)}. Assumption: it tries "
        f"the edge route ({signed(rd['main_success_points'])} if it gets there); a fall is equally "
        f"likely from each of the four edge squares, after 2–5 ordinary steps, so a fall scores "
        f"{', '.join(signed(x) for x in rd['main_fall_points'])} (mean "
        f"{signed(rd['main_fall_mean'], 1)}). If every fall came at the very first step (−100) "
        f"trying would score {signed(rd['main_try_if_fall_at_first_step'], 1)}; if every fall came "
        f"from the last edge square, {signed(rd['main_try_if_fall_from_last_edge_square'], 1)}. "
        f"Under the main rules trying beats sitting once the mouse is more than "
        f"{percent(rd['main_break_even'], 1)} sure.\n")
    add(f"Step cost put back, fall still −200 (`STEP_COST_RULES`; only the step cost differs "
        f"from the second rules): sitting until the time-out costs {signed(rd['step_cost_sit'])}; "
        f"trying with the same 60/40 odds scores {signed(rd['step_cost_try'], 1)} (success "
        f"{signed(rd['step_cost_success_points'])}, a fall "
        f"{', '.join(signed(x) for x in rd['step_cost_fall_points'])}, mean "
        f"{signed(rd['step_cost_fall_mean'], 1)}). Trying loses less, so it tries. Break-even: "
        f"{percent(rd['step_cost_break_even'], 1)} sure.\n")

    add("## Checks (`run_checks`): all passed\n")
    for c in checks:
        add(f"- {c}")
    add("")
    Path(path).write_text("\n".join(L), encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=SUMMARY_PATH)
    out = write_summary(ap.parse_args().out)
    print(f"checks passed; wrote {out}")
