"""Scripted rule check over one block of Python the editor wants to run. A fixed list, no judgment.

    python3 harness/rule_check.py --code block.py [--run <run>] [--out check.json]

It looks only for training and fitting, the two things the rules ban that the sandbox cannot stop:
  training   torch, jax, tensorflow and other autograd libraries; backward passes, gradients, optimisers
  fitting    scikit-learn, scipy.optimize, statsmodels and the like; least-squares and solve-style calls
             (lstsq, solve, pinv, polyfit, curve_fit, minimize, .fit, ...)
A block with a banned name is refused: the runner sends it back unrun with the reason and does not count it as a Python
run. It does not make the run invalid. Files, other programs, the network and the simulator are the sandbox's job
(sandbox.py), not this check's.
It reads names only. It cannot catch fitting or gradient descent written out by hand, or a name built while the code
runs (README.md, "Not here, or not checked"). Every block that runs is kept in the run folder for a later audit.
Two scans: the parsed code (imports, calls, attribute names), and the text with comments removed (catches the most
distinctive banned names written inside strings). A block that does not parse is reported, not refused.
Writes JSON: refused, flags (rule, line, text), warnings, the code's sha256. With --run the check is logged in the ledger.
"""
from __future__ import annotations
import argparse, ast, hashlib, io, json, pathlib, re, tokenize

BANNED_MODULES = {   # importing these, or anything inside them
    "training": ("torch", "jax", "jaxlib", "tensorflow", "keras", "optax", "flax", "functorch", "autograd", "mxnet"),
    "fitting": ("sklearn", "scipy.optimize", "statsmodels", "lmfit", "xgboost", "lightgbm"),
}
BANNED_CALLS = {     # calling, importing or naming these (f(...), x.f(...), x.f, from m import f)
    "training": ("backward", "grad", "value_and_grad", "GradientTape", "zero_grad", "requires_grad_", "requires_grad", "grad_fn"),
    "fitting": ("lstsq", "solve", "solve_triangular", "cho_solve", "lu_solve", "solve_banded", "tensorsolve", "pinv", "pinvh",
                "polyfit", "chebfit", "legfit", "lagfit", "hermfit", "hermefit", "curve_fit", "least_squares", "leastsq", "nnls",
                "lsq_linear", "minimize", "minimize_scalar", "fmin", "fmin_bfgs", "fmin_l_bfgs_b", "fmin_cg", "fmin_powell",
                "basinhopping", "differential_evolution", "dual_annealing", "fit", "partial_fit", "fit_transform", "fit_predict"),
}
TEXT_WORDS = {       # also caught anywhere in the text outside comments, for example inside a string
    "training": ("autograd", "requires_grad", "value_and_grad", "GradientTape", "torch.optim"),
    "fitting": ("lstsq", "pinv", "pinvh", "polyfit", "curve_fit", "least_squares", "leastsq", "nnls", "lsq_linear", "sklearn", "statsmodels",
                "scipy.optimize"),
}


def _module_category(name: str):
    for cat, names in BANNED_MODULES.items():
        if any(name == n or name.startswith(n + ".") for n in names): return cat
    return None


def _name_category(name: str):
    for cat, names in BANNED_CALLS.items():
        if name in names: return cat
    return None


def banned_text() -> str:
    """The banned list in words, for the editor's prompt (prompt_build.py)."""
    return "; ".join(f"{cat}: the modules {', '.join(BANNED_MODULES[cat])} and the names {', '.join(BANNED_CALLS[cat])}" for cat in BANNED_MODULES)


def check(code: str) -> dict:
    flags, warnings = [], []

    def flag(rule, line, text): flags.append({"rule": rule, "line": int(line), "text": str(text)[:160]})

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        tree = None
        warnings.append({"rule": "parse", "line": int(e.lineno or 0), "text": f"does not parse, so it cannot run: {e.msg}"})
    if tree is not None:
        for node in ast.walk(tree):
            line = getattr(node, "lineno", 0)
            if isinstance(node, ast.Import):
                for a in node.names:
                    cat = _module_category(a.name)
                    if cat: flag(cat, line, f"import {a.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                cat = _module_category(mod)
                if cat: flag(cat, line, f"from {mod} import ...")
                for a in node.names:
                    cat = _module_category(f"{mod}.{a.name}") or _name_category(a.name)
                    if cat: flag(cat, line, f"from {mod} import {a.name}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                cat = _name_category(node.func.id)
                if cat: flag(cat, line, f"{node.func.id}()")
            elif isinstance(node, ast.Attribute):
                cat = _name_category(node.attr)
                if cat: flag(cat, line, ast.unparse(node))
    # text scan, comments removed
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
        text = tokenize.untokenize(toks)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        text = "\n".join(l.split("#", 1)[0] for l in code.splitlines())
    for cat, words in TEXT_WORDS.items():
        for w in words:
            for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])", text):
                line = text.count("\n", 0, m.start()) + 1
                if not any(f["line"] == line for f in flags): flag(cat, line, f"banned name {w!r} in the text")
    return {"refused": bool(flags), "flags": flags, "warnings": warnings, "sha256": hashlib.sha256(code.encode()).hexdigest(),
            "checks": "training and fitting names only"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", required=True); ap.add_argument("--run"); ap.add_argument("--out")
    a = ap.parse_args()
    res = check(pathlib.Path(a.code).read_text())
    res["code"] = str(pathlib.Path(a.code).resolve())
    if a.run:
        import ledger
        with ledger.locked(a.run) as st:
            res["at"] = ledger.now()
            st["rule_checks"].append({k: res[k] for k in ("at", "code", "sha256", "refused", "flags")})
    if a.out:
        import common
        common.write_json(a.out, res)
    print(json.dumps({k: res[k] for k in ("refused", "flags")}, indent=1))
    raise SystemExit(1 if res["refused"] else 0)


if __name__ == "__main__":
    main()
