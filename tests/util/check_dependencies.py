#!/usr/bin/env python3
"""Checks that every #include in src/ follows the module table below.

    check_dependencies.py <src dir>
        exits with 1 if any include breaks a rule
    check_dependencies.py --self-test
        exits with 1 unless the rules give the expected result for every case of SELF_TEST_CASES

Rules, for a file of module m (its folder under src/; files directly in src/ belong to main):
    "m/..."         allowed
    "x/..."         allowed only if m may use x, and then only the public header "x/x.h" (or one of
                    MORE_PUBLIC_HEADERS)
    "file.h"        a private header, which must be in the same folder
    "...cu"         never
    "../..."        never
A folder in src/ that is not a module of the table is an error as well.

The table: "May use" is transitive. A layer name stands for every module of that layer, "all below" for every
module above in the table. A module may only use modules that come before it, so there are no cycles.
"""

import re
import sys
import tempfile
from pathlib import Path

INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')

# the modules from the bottom up: layer, module, what it may use
MODULE_TABLE = [
    ("core", "config", ""),
    ("core", "timers", "config"),
    ("core", "mpi", "config, timers"),
    ("core", "logging", "mpi"),
    ("core", "math", "config"),
    ("core", "device", "logging, timers"),
    ("core", "profile", "timers, mpi, logging, device"),
    ("libraries", "seed", "math"),
    ("libraries", "keys", "math"),
    ("libraries", "ngbtree", "keys, device"),
    ("libraries", "voronoi_cell", "ngbtree"),
    ("libraries", "gas", "math"),
    ("libraries", "riemann", "gas"),
    ("ranks", "domain", "keys, mpi, device"),
    ("ranks", "ghosts", "domain, ngbtree, mpi, device"),
    ("ranks", "migration", "domain, mpi, device"),
    ("mesh", "mesh", "voronoi_cell, ghosts, seed, device, timers"),
    ("time", "timesteps", "mesh, ghosts"),
    ("physics", "mesh_motion", "gas, mesh"),
    ("physics", "gradients", "gas, mesh, timesteps"),
    ("physics", "hydro", "riemann, gradients, timesteps"),
    ("physics", "signals", "gas, mesh"),
    ("physics", "gravity_static", "gas, timesteps"),
    ("physics", "turbulence", "gas, timesteps"),
    ("physics", "astro", "gas, timesteps, hydro, gravity_static"),
    ("app", "cells", "physics, time, migration"),
    ("app", "params", "all below"),
    ("app", "io", "all below"),
    ("app", "simulation", "all below"),
    ("app", "setup", "all below"),
    ("app", "integrator", "all below"),
    ("app", "main", "all below"),
]

# headers that are public besides "x/x.h": the subset of TOML that params reads the config file with
MORE_PUBLIC_HEADERS = {"config/toml.h"}


def main():
    args = sys.argv[1:]
    if len(args) != 1:
        sys.exit(__doc__)

    may_use = read_module_table()
    if args[0] == "--self-test":
        ok = self_test(may_use)
    else:
        ok = report(check_includes(Path(args[0]), may_use))
    sys.exit(0 if ok else 1)


# ==========================================================
# the module table
# ==========================================================


def read_module_table():
    """Every module of the table, with the set of modules it may use, directly or through others."""
    layers = {}
    for layer, module, _ in MODULE_TABLE:
        layers.setdefault(layer, []).append(module)

    direct = {}
    for index, (_, module, cell) in enumerate(MODULE_TABLE):
        earlier = [m for _, m, _ in MODULE_TABLE[:index]]
        direct[module] = expand(cell, module, earlier, layers)
    return {module: reachable(module, direct) for module in direct}


def expand(cell, module, earlier, layers):
    """The modules one "may use" text names; each of them must come before the module in the table."""
    if not cell:
        return set()
    names = set()
    for token in (t.strip() for t in cell.split(",")):
        if token == "all below":
            names.update(earlier)
        elif token in layers:
            names.update(layers[token])
        else:
            names.add(token)
    later = names - set(earlier)
    if later:
        sys.exit(f"{module} may only use modules above it in the table, not {', '.join(sorted(later))}")
    return names


def reachable(module, direct):
    """Every module that module uses, directly or through other modules."""
    found, todo = set(), list(direct[module])
    while todo:
        other = todo.pop()
        if other not in found:
            found.add(other)
            todo.extend(direct[other])
    return found


# ==========================================================
# the includes
# ==========================================================


def check_includes(src, may_use):
    """Every include that breaks a rule, as (file, line number, message)."""
    errors = []
    for path in sorted(p for p in src.rglob("*") if p.suffix in (".cu", ".h")):
        module = module_of(path, src)
        if module not in may_use:
            errors.append((path, 1, f"folder {module} is not a module of the table"))
            continue
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            match = INCLUDE.match(line)
            if match:
                message = include_error(match.group(1), path, module, may_use)
                if message:
                    errors.append((path, number, message))
    return errors


def module_of(path, src):
    parts = path.relative_to(src).parts
    return parts[0] if len(parts) > 1 else "main"


def include_error(target, path, module, may_use):
    """Why a file of module may not include target; None if it may."""
    if target.endswith(".cu"):
        return f'includes a .cu file: "{target}"'
    if "../" in target:
        return f'includes a path with "../": "{target}"'
    if "/" not in target:
        if not (path.parent / target).is_file():
            return f'"{target}" is not a header in the folder of this file'
        return None

    other = target.split("/")[0]
    if other == module:
        return None
    if other not in may_use:
        return f'{other} is not a module of the table: "{target}"'
    if other not in may_use[module]:
        return f'{module} may not use {other}: "{target}"'
    if target != f"{other}/{other}.h" and target not in MORE_PUBLIC_HEADERS:
        return f'only the public header "{other}/{other}.h" of {other} may be included: "{target}"'
    return None


# ==========================================================
# the result
# ==========================================================


def report(errors):
    for path, number, message in errors:
        print(f"{path}:{number}: {message}")
    if errors:
        print(f"dependency check: {len(errors)} include(s) break the module table")
    else:
        print("dependency check: every include follows the module table")
    return not errors


# ==========================================================
# the self-test
# ==========================================================

# (module of the including file, the include, a part of the expected error or None if it is allowed)
SELF_TEST_CASES = [
    ("cells", "hydro/hydro.h", None),
    ("cells", "timesteps/timesteps.h", None),
    ("cells", "integrator/integrator.h", "cells may not use integrator"),
    ("math", "config/config.h", None),
    ("math", "config/toml.h", None),  # one of MORE_PUBLIC_HEADERS
    ("math", "config/other.h", 'only the public header "config/config.h"'),
    ("math", "device/device.h", "math may not use device"),
    ("gas", "math/math.h", None),
    ("gas", "../math/math.h", 'a path with "../"'),
    ("main", "integrator/integrator.h", None),
    ("main", "nothing/nothing.h", "nothing is not a module of the table"),
    ("ngbtree", "device/device.h", None),
    ("ngbtree", "math/math.h", None),  # only through keys
    ("ngbtree", "ngbtree/anything.h", None),  # its own module
    ("ngbtree", "device/memory.h", 'only the public header "device/device.h"'),
    ("ngbtree", "tree.h", None),  # exists in the folder below
    ("ngbtree", "missing.h", "not a header in the folder"),
    ("ngbtree", "search.cu", "a .cu file"),
]


def self_test(may_use):
    """True if every case of SELF_TEST_CASES gives its expected result, and a folder outside the table is found."""
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        for header in ("ngbtree/tree.h", "extra/extra.h"):
            (src / header).parent.mkdir()
            (src / header).write_text("#pragma once\n")

        for module, target, expected in SELF_TEST_CASES:
            message = include_error(target, src / module / "file.cu", module, may_use)
            if expected is None and message is not None:
                failures.append(f'{module} including "{target}": expected no error, got: {message}')
            elif expected is not None and (message is None or expected not in message):
                failures.append(f'{module} including "{target}": expected "{expected}", got: {message}')

        folders = [module_of(path, src) for path, _, _ in check_includes(src, may_use)]
        if folders != ["extra"]:
            failures.append(f"a tree with the folders ngbtree and extra: expected an error for extra only, got {folders}")

    for failure in failures:
        print(failure)
    if not failures:
        print(f"dependency check self-test: all {len(SELF_TEST_CASES) + 1} cases give the expected result")
    return not failures


if __name__ == "__main__":
    main()
