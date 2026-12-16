#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A short tour of axtb, an extended tight binding program.

    https://github.com/atomsforhumanity/axtb        pip install axtb

The tour runs one molecule through axtb's three kinds of method and writes one page of results:

  1. GFN-FF (a force field), GFN2-xTB and g-xTB 2.0.1, each with an energy and gradient and
     with an analytic Hessian: frequencies, IR intensities and thermochemistry
  2. the molecular orbitals of the main method (drawn on the page around the HOMO-LUMO gap)
  3. the energy in water: GFN2-xTB with its ALPB implicit solvent, and g-xTB with GFN2-xTB's
     solvation energy added, as one calculation

It writes, into the current directory:

  axtb_tour.html    the report: one self-contained file, open it in a browser
  axtb_tour.json    the same data (a "summary" block comes first)
  caffeine.xyz      the geometry of the built-in molecule, so that the code on the page runs as it is

Usage:

  python axtb_tour.py                   caffeine (well under a second of calculations)
  python axtb_tour.py --xyz mol.xyz     your own molecule (an XYZ file, coordinates in angstrom)
  python axtb_tour.py --xyz mol.xyz --relax
                                        the same, relaxed with each method first (needs the package qcopt)
  python axtb_tour.py --threads 4       at most 4 threads (default: axtb's own choice, see --help)
  python axtb_tour.py --help            the other options (--charge, --multiplicity, --method)

It needs only what `pip install axtb` installs: axtb, qcdata and numpy.

The page's design, its 3D view and its spectrum are those of linus_tour.py, the tour of the
Hartree-Fock and DFT program linus (https://github.com/atomsforhumanity/linus, MIT licence,
Atoms for Humanity).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time

TOUR_VERSION = "1.0"
EH_TO_KCAL = 627.5094740628974  # kcal/mol per Eh (CODATA 2022, as qcref.constants.HARTREE_TO_KCAL_PER_MOL)
AU_TO_DEBYE = 2.541746473  # debye per e*bohr
EH_TO_EV = 27.211386245988  # eV per Eh
BOHR_TO_ANGSTROM = 0.529177210544  # CODATA 2022, as qcdata
REPO = "https://github.com/atomsforhumanity/axtb"
LINKS = {
    "repo": REPO,
    "python": REPO + "/blob/main/docs/python.md",
    "threads": REPO + "/blob/main/docs/python.md#threads",
    "validation": REPO + "/blob/main/docs/validation.md",
    "roadmap": REPO + "/blob/main/docs/roadmap.md",
    "solvent": REPO + "#g-xtb-in-implicit-solvent",
    "hessians": REPO + "#hessians",
    "use": REPO + "#use",
    "releases": REPO + "/releases",
    "issues": REPO + "/issues",
    "qcopt": "https://pypi.org/project/qcopt/",
}
THREEDMOL = {
    "src": "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.5.3/3Dmol-min.js",
    "integrity": "sha512-MvPSUXDx79leVqN1wGTdaRoGjRC8cqwxPvMmN5i1D7tYqcSIFR0QY4/oG3bP25C33UyiNfQ75hFKEPFKx8wK6Q==",
}

# The methods of the tour, in the order of the page: (axtb's name, label, kind).
METHODS = [("gfnff", "GFN-FF", "ff"), ("gfn2", "GFN2-xTB", "scf"), ("gxtb-v2.0.1", "g-xTB 2.0.1", "scf")]
LABELS = {"gfnff": "GFN-FF", "gfn2": "GFN2-xTB", "gxtb-v2.0.1": "g-xTB 2.0.1", "gxtb-v1.1": "g-xTB 1.1"}
DEFAULT_METHOD = "gxtb-v2.0.1"

# Caffeine at the minimum of each method (angstrom). Each was optimized with qcopt 0.3.0 and
# axtb 0.3.0 from the structure of axtb's tests (tests/structures/caffeine.xyz, which is
# app/04-caffeine.xyz of dftd4) until the largest gradient component was below 1e-6 Eh/bohr.
CAFFEINE = {
    "gfnff": """24
caffeine, C8H10N4O2: GFN-FF minimum (axtb 0.3.0), coordinates in angstrom
C     -3.25822542    -1.11087738    -0.00056105
N     -2.29638676    -0.01729849     0.01596211
C     -0.92519940    -0.16347771     0.00779175
C     -0.40185850     1.11910207     0.02891289
N     -1.39889810     2.02579268     0.04949235
C     -2.52325603     1.34030253     0.04164420
H     -3.50339037     1.79430520     0.05382081
N      1.00007667     1.31217887     0.02591862
C      1.85339808     0.20905087     0.00215460
O      3.06455789     0.35905269    -0.00056058
N      1.29390673    -1.08091052    -0.01689920
C     -0.08338255    -1.33537976    -0.01753082
O     -0.54465259    -2.46460375    -0.03657531
C      2.18834999    -2.20688529    -0.06817551
H      1.72485887    -3.06090358     0.42370803
H      2.39449398    -2.45811696    -1.10659689
H      3.12146140    -1.95202893     0.43246258
C      1.54804486     2.64620753     0.04661476
H      1.20858347     3.19621924    -0.82859439
H      1.22120762     3.16349077     0.94624093
H      2.63576476     2.58929740     0.03782789
H     -2.72361837    -2.05943226    -0.02242531
H     -3.88892388    -1.03848481    -0.88338627
H     -3.87914553    -1.07386641     0.89134086
""",
    "gfn2": """24
caffeine, C8H10N4O2: GFN2-xTB minimum (axtb 0.3.0), coordinates in angstrom
C     -3.26499598    -1.05715366     0.04147698
N     -2.27193301    -0.01814814     0.03673822
C     -0.90985450    -0.20422461     0.01226122
C     -0.36518499     1.07217642     0.01754890
N     -1.34167096     2.00550353     0.04402466
C     -2.46118194     1.31347332     0.05471269
H     -3.43324223     1.76455272     0.07573316
N      0.97780846     1.28042314    -0.00221381
C      1.83188062     0.19830020    -0.02833882
O      3.03564905     0.33301882    -0.04663510
N      1.25385197    -1.06613838    -0.03294262
C     -0.10429808    -1.38675772    -0.01418443
O     -0.49963361    -2.53894373    -0.02054146
C      2.20207627    -2.16803404    -0.06083591
H      1.63067043    -3.09316260    -0.06176362
H      2.82051314    -2.10041309    -0.95528251
H      2.84961289    -2.12016107     0.81407893
C      1.50658936     2.62665701     0.00411395
H      1.14519688     3.16692300    -0.87048986
H      1.17435786     3.14713862     0.90196971
H      2.59221252     2.55751304    -0.01451813
H     -2.75201176    -2.01766986     0.02232000
H     -3.90892751    -0.97116030    -0.83524235
H     -3.87971807    -0.99097861     0.94059726
""",
    "gxtb-v2.0.1": """24
caffeine, C8H10N4O2: g-xTB 2.0.1 minimum (axtb 0.3.0), coordinates in angstrom
C     -3.26682107    -1.07516367    -0.04470524
N     -2.27291025    -0.01770021    -0.04851269
C     -0.90360368    -0.18942199    -0.01309303
C     -0.37980681     1.07000640    -0.03263098
N     -1.34658022     2.01632458    -0.07823995
C     -2.46416959     1.30758589    -0.08595228
H     -3.44648071     1.74500130    -0.11920727
N      0.96671534     1.27814868    -0.00721508
C      1.82857141     0.20583807     0.03915492
O      3.03176131     0.35490953     0.06278860
N      1.24645126    -1.05902056     0.05750170
C     -0.11766504    -1.37810553     0.03445463
O     -0.53383918    -2.51825588     0.05345932
C      2.20050906    -2.16114404     0.10671061
H      1.62990378    -3.08227515     0.11672725
H      2.85483387    -2.12226408    -0.76165064
H      2.81474976    -2.07826860     1.00088293
C      1.52764008     2.61974949    -0.02795910
H      0.69348375     3.31320643    -0.06424519
H      2.12924534     2.78275239     0.86586868
H      2.16941685     2.73864318    -0.90054925
H     -3.11872393    -1.72155499    -0.90769971
H     -4.25610721    -0.61872431    -0.07859485
H     -3.15880731    -1.67753292     0.85529368
""",
}


def say(text: str = "") -> None:
    print(text, flush=True)


# ------------------------------------------------------------------------------- the machine


def cpus() -> tuple[int, int | None]:
    """(CPUs this process may use, physical cores among them or None when the system does not say).

    The first number is what axtb takes when no thread count is given (os.sched_getaffinity,
    which respects taskset and a batch system's core mask).
    """
    logical = os.cpu_count() or 1
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = list(range(logical))
    physical = None
    if sys.platform.startswith("linux"):
        cores = set()
        for cpu in allowed:
            base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
            try:
                with open(base + "physical_package_id") as f, open(base + "core_id") as g:
                    cores.add((f.read().strip(), g.read().strip()))
            except OSError:
                cores = set()
                break
        physical = len(cores) or None
    elif sys.platform == "darwin":
        try:
            physical = int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=5).stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            physical = None
    return len(allowed), physical


def cpu_model() -> str:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith(("model name", "hardware")):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


# ------------------------------------------------------------------------------- the molecule

COVALENT = {  # covalent radii in angstrom (Cordero et al. 2008), for drawing bonds only
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39,
    "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44,
    "Ba": 2.15, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Pb": 1.46, "Bi": 1.48,
}


def find_bonds(symbols, xyz) -> list[list[int]]:
    """Pairs of atoms closer than the sum of their covalent radii plus 0.4 angstrom (for drawing)."""
    import numpy as np

    n, bonds = len(symbols), []
    rad = [COVALENT.get(s, 1.4) for s in symbols]
    for i in range(n):
        for j in range(i + 1, n):
            if symbols[i] == "H" and symbols[j] == "H" and n > 2:
                continue
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if 0.4 < d < rad[i] + rad[j] + 0.4:
                bonds.append([i, j])
    return bonds


def display_frame(xyz):
    """Center and principal axes of the atoms: the page looks along the axis of least extent."""
    import numpy as np

    center = xyz.mean(axis=0)
    if len(xyz) < 2:
        return center, np.eye(3)
    _, _, vt = np.linalg.svd(xyz - center, full_matrices=True)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1.0
    return center, vt


def superpose(xyz, ref):
    """The rotation and shift that put `xyz` on `ref` with the least RMSD (Kabsch): (R, t, rmsd).

    A point p of `xyz` goes to p @ R.T + t. The methods' minima differ a little; the page draws
    them in one frame, so that the molecule does not jump when the reader changes the method.
    """
    import numpy as np

    ca, cb = xyz.mean(axis=0), ref.mean(axis=0)
    u, _, vt = np.linalg.svd((xyz - ca).T @ (ref - cb))
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = (u @ np.diag([1.0, 1.0, d]) @ vt).T
    shift = cb - ca @ rot.T
    moved = xyz @ rot.T + shift
    return rot, shift, float(np.sqrt(((moved - ref) ** 2).sum(axis=1).mean()))


def describe_modes(symbols, xyz, bonds, modes) -> list[dict]:
    """For each normal mode: the atoms that move most and the bond whose length changes most.

    These are plain geometric facts about the displacement vectors, not an assignment.
    """
    import numpy as np

    notes = []
    for d in modes:
        amp = np.linalg.norm(d, axis=1)
        top = float(amp.max()) or 1.0
        order = [int(i) for i in np.argsort(-amp)[:4] if amp[i] >= 0.6 * top]
        best = None
        for i, j in bonds:
            e = xyz[j] - xyz[i]
            dr = float(np.dot(d[j] - d[i], e / np.linalg.norm(e)))
            if best is None or abs(dr) > abs(best[2]):
                best = (i, j, dr)
        note = {"atoms": order}
        if best is not None and abs(best[2]) >= 0.6 * top:
            note["bond"] = [best[0], best[1]]
        notes.append(note)
    return notes


# ------------------------------------------------------------------------------- the orbitals
#
# With the keyword output.orbitals axtb returns the SCF orbitals in qcdata's Wavefunction: the
# coefficients (basis functions x orbitals) and the basis set they expand in, one spherical
# shell per tight-binding shell, the 2l + 1 functions of a shell in the order m = -l..l, each
# with unit norm. The functions below put orbitals on a grid for the page's surfaces.

# The real solid harmonics r^l S_lm of l = 0..3 as polynomials in (x, y, z), m = -l..l, with the
# usual signs (no Condon-Shortley phase). Their norms are computed, not typed (see _angular_norms).
_SOLID = {
    0: [lambda x, y, z: 1.0 + 0.0 * x],
    1: [lambda x, y, z: y, lambda x, y, z: z, lambda x, y, z: x],
    2: [
        lambda x, y, z: x * y,
        lambda x, y, z: y * z,
        lambda x, y, z: 2 * z * z - x * x - y * y,
        lambda x, y, z: x * z,
        lambda x, y, z: x * x - y * y,
    ],
    3: [
        lambda x, y, z: y * (3 * x * x - y * y),
        lambda x, y, z: x * y * z,
        lambda x, y, z: y * (4 * z * z - x * x - y * y),
        lambda x, y, z: z * (2 * z * z - 3 * x * x - 3 * y * y),
        lambda x, y, z: x * (4 * z * z - x * x - y * y),
        lambda x, y, z: z * (x * x - y * y),
        lambda x, y, z: x * (x * x - 3 * y * y),
    ],
}
_ANGULAR: dict[int, list[float]] = {}


def _angular_norms(l: int) -> list[float]:
    """The integral of each polynomial's square over the unit sphere, by a quadrature that is exact for it."""
    import numpy as np

    if l not in _ANGULAR:
        t, wt = np.polynomial.legendre.leggauss(8)
        phi = 2 * math.pi * (np.arange(16) + 0.5) / 16
        ct, ph = np.meshgrid(t, phi, indexing="ij")
        st = np.sqrt(1 - ct * ct)
        x, y, z = st * np.cos(ph), st * np.sin(ph), ct
        w = np.outer(wt, np.full(16, 2 * math.pi / 16))
        _ANGULAR[l] = [float((w * f(x, y, z) ** 2).sum()) for f in _SOLID[l]]
    return _ANGULAR[l]


def basis_on_points(basis, centers, points):
    """The basis functions of a qcdata BasisSet at `points` (bohr, n x 3): an array (functions, n).

    Each function is r^l S_lm(r - R) sum_k c_k exp(-a_k |r - R|^2), scaled to unit norm with the
    analytic integral of its square, so that only the shells' exponents, the ratios of their
    contraction coefficients and the order of the functions are taken from the basis set.
    """
    import numpy as np

    if str(getattr(basis.ao_convention.spherical_order, "value", basis.ao_convention.spherical_order)) != "increasing_m":
        raise ValueError("this reader takes spherical shells in the order m = -l..l (axtb's)")
    pts = np.asarray(points, dtype=float)
    rows = []
    for shell in basis.shells:
        l = int(shell.angular_momentum)
        if not shell.pure and l > 1:
            raise ValueError("this reader takes spherical shells (axtb's), not Cartesian ones")
        if l not in _SOLID:
            raise ValueError(f"this reader draws shells up to f, not l = {l}")
        a, c = np.asarray(shell.exponents, float), np.asarray(shell.coefficients, float)
        d = pts - np.asarray(centers[shell.center], float)
        r2 = np.einsum("ij,ij->i", d, d)
        radial = np.exp(-np.outer(r2, a)) @ c
        # the radial integral of r^(2l+2) [sum_k c_k exp(-a_k r^2)]^2
        ab = a[:, None] + a[None, :]
        radial_norm = float((np.outer(c, c) * math.gamma(l + 1.5) / (2 * ab ** (l + 1.5))).sum())
        for f, angular_norm in zip(_SOLID[l], _angular_norms(l)):
            rows.append(f(d[:, 0], d[:, 1], d[:, 2]) * radial / math.sqrt(angular_norm * radial_norm))
    return np.array(rows)


def orbital_grid(xyz_view, margin=4.5, spacing=0.3, max_points=40 ** 3):
    """(origin, spacing, (nx, ny, nz)) of a box around the atoms (bohr, in the page's viewing frame)."""
    lo, hi = xyz_view.min(axis=0) - margin, xyz_view.max(axis=0) + margin
    span = hi - lo
    h = max(spacing, (float(span.prod()) / max_points) ** (1.0 / 3.0))
    while True:
        n = tuple(int(math.ceil(s / h)) + 1 for s in span)
        if n[0] * n[1] * n[2] <= max_points:
            return lo, h, n
        h *= 1.02


def orbital_levels(wavefunction) -> dict:
    """Energies and occupations of the orbitals (alpha spin for an unrestricted wavefunction), HOMO and LUMO."""
    import numpy as np

    orb = wavefunction.orbitals
    energies = np.asarray(orb.energies_a, dtype=float)
    occ_a, occ_b = np.asarray(orb.occupations_a, dtype=float), np.asarray(orb.occupations_b, dtype=float)
    restricted = str(getattr(orb.spin, "value", orb.spin)) == "restricted"
    electrons = occ_a + occ_b if restricted else occ_a  # electrons drawn on a level
    order = np.argsort(energies, kind="stable")
    occupied = [k for k, i in enumerate(order) if occ_a[i] > 0.5]
    if not occupied:
        raise ValueError("no occupied orbitals")
    homo = occupied[-1]
    lumo = homo + 1 if homo + 1 < len(order) else None
    return {
        "order": order, "energies": energies[order], "electrons": electrons[order], "homo": homo, "lumo": lumo,
        "spin": None if restricted else "alpha",
        "gap_ev": float(energies[order][lumo] - energies[order][homo]) * EH_TO_EV if lumo is not None else None,
        "homo_ev": float(energies[order][homo]) * EH_TO_EV,
        "lumo_ev": float(energies[order][lumo]) * EH_TO_EV if lumo is not None else None,
        "electronic_temperature": float(orb.electronic_temperature or 0.0),
    }


def frontier_orbitals(wavefunction, geometry_bohr, center, axes, below=1, above=1, levels=5) -> dict:
    """The orbitals around the HOMO-LUMO gap on a grid, with the checks the page reports.

    `center` (angstrom) and `axes` are the page's viewing frame (display_frame): the grid is a box
    along those axes, so the surfaces sit on the molecule as the page draws it. The values are
    stored as one signed byte per point, sign(v) sqrt(|v| / largest) * 127, which keeps small
    values (where the surfaces are) finer than large ones.
    """
    import base64
    import numpy as np

    lv = orbital_levels(wavefunction)
    orb, homo, lumo, n_orb = wavefunction.orbitals, lv["homo"], lv["lumo"], len(lv["order"])
    if orb.coefficients_a is None or wavefunction.basis is None:
        raise ValueError("the result has no orbital coefficients (keyword output.orbitals)")
    coefficients = np.asarray(orb.coefficients_a, dtype=float)[:, lv["order"]]

    def name(i):
        if i <= homo:
            return "HOMO" if i == homo else f"HOMO−{homo - i}"
        return "LUMO" if i == lumo else f"LUMO+{i - lumo}"

    ladder = [{"index": i, "name": name(i), "energy_ev": float(lv["energies"][i]) * EH_TO_EV, "occupation": float(lv["electrons"][i])}
              for i in range(max(0, homo - levels + 1), min(n_orb, homo + levels + 1))]
    picks = [i for i in range(homo - below, homo + above + 2) if 0 <= i < n_orb]

    geometry_bohr = np.asarray(geometry_bohr, dtype=float)
    center_b, axes = np.asarray(center, dtype=float) / BOHR_TO_ANGSTROM, np.asarray(axes, dtype=float)
    atoms_view = (geometry_bohr - center_b) @ axes.T
    # about 64 000 points for a small molecule (0.5 bohr apart for caffeine), more for a large one
    origin, h, n = orbital_grid(atoms_view, max_points=min(max(40 ** 3, 1300 * len(geometry_bohr)), 400_000))
    gx, gy, gz = (origin[k] + h * np.arange(n[k]) for k in range(3))
    view_pts = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    values = coefficients[:, picks].T @ basis_on_points(wavefunction.basis, geometry_bohr, view_pts @ axes + center_b)

    dv = h ** 3
    overlap = (values @ values.T) * dv  # on the grid: 1 on the diagonal and 0 elsewhere, if all is right
    shown = []
    for k, i in enumerate(picks):
        v = values[k]
        top = float(np.abs(v).max()) or 1.0
        q = np.round(np.sign(v) * np.sqrt(np.abs(v) / top) * 127.0).astype("i1")
        shown.append({
            "index": i, "name": name(i), "energy_ev": float(lv["energies"][i]) * EH_TO_EV, "occupation": float(lv["electrons"][i]),
            "norm_on_grid": float(overlap[k, k]),
            "top": top, "values_b64_int8_sqrt": base64.b64encode(q.tobytes()).decode("ascii"),
        })
    off = overlap - np.diag(np.diag(overlap))
    kh, kl = (picks.index(homo), picks.index(lumo)) if lumo in picks else (None, None)
    return {
        "spin": lv["spin"], "n_orbitals": n_orb, "homo": homo, "lumo": lumo, "gap_ev": lv["gap_ev"],
        "electronic_temperature": lv["electronic_temperature"],
        "ladder": ladder, "shown": shown,
        "grid": {"origin_bohr": [float(v) for v in origin], "spacing_bohr": float(h), "n": [int(v) for v in n],
                 "margin_bohr": 4.5, "frame": "the page's viewing frame; x is the slowest index, z the fastest"},
        "checks": {
            "norms_on_grid": [float(overlap[k, k]) for k in range(len(picks))],
            "homo_lumo_overlap_on_grid": float(overlap[kh, kl]) if kh is not None else None,
            "largest_overlap_on_grid": float(np.abs(off).max()) if len(picks) > 1 else 0.0,
        },
    }


# ------------------------------------------------------------------------------- where the time went
#
# axtb returns the seconds of named phases in out.execution.timings: the phases of the single
# point (energy and gradient), those of a Hessian with the prefix "hessian:", and "total", the
# whole call. A key "a: b" is a part of the key "a" when the result has both (g-xTB's
# "setup: integrals" is inside "setup"), and "hessian:total" is the sum of the Hessian's phases.
# The tour adds the keys up by kind of work; a part is listed but not added twice, and whatever
# the named phases do not cover is "not attributed".

KINDS = [
    ("setup", "Set-up", "integrals, the classical energy terms and the start of the SCF"),
    ("scf", "SCF iterations", "building and diagonalizing the Hamiltonian until the charges are self-consistent"),
    ("gradient", "Gradient", "the first derivatives; for GFN-FF its energy terms with their gradients"),
    ("reference", "Hessian: reference", "the tightly converged SCF a Hessian starts from (GFN-FF: its energy and gradient)"),
    ("response", "Hessian: perturbations and response", "how the charges or the density respond to each displacement (the coupled-perturbed equations)"),
    ("explicit", "Hessian: explicit second derivatives", "second derivatives of the integrals and of the classical terms"),
    ("other", "Other named phases", "phases this tour's table does not class"),
    ("unattributed", "Not attributed", "time that no named phase covers"),
]
_SINGLE_POINT_KIND = {"setup": "setup", "classical": "setup", "integrals": "setup", "cholesky": "setup", "scf": "scf", "gradient": "gradient"}
_HESSIAN_KIND = {
    "reference scf": "reference", "energy+gradient": "reference",
    "chi0": "response", "kernel+potential derivatives": "response", "skeleton responses": "response", "solve": "response",
    "response terms": "response", "tangents": "response", "perturbations": "response", "response": "response",
    "eeq response": "response",
    "explicit: integrals": "explicit", "explicit: electrostatics+repulsion": "explicit", "explicit integrals": "explicit",
    "columns": "explicit",
}


def attribute_timings(timings: dict, force_field: bool) -> dict:
    """Group out.execution.timings by kind of work; nothing is dropped and nothing counted twice."""
    t = {k: float(v) for k, v in timings.items()}
    total = t.get("total", 0.0)
    kinds = dict.fromkeys((k[0] for k in KINDS), 0.0)
    rows, counted = [], 0.0
    for key, sec in t.items():
        if key in ("total", "hessian:total"):
            continue
        if key.startswith("hessian:"):
            kind = _HESSIAN_KIND.get(key[len("hessian:"):], "other")
            rows.append({"key": key, "seconds": sec, "kind": kind, "part_of": "hessian:total" if "hessian:total" in t else None})
        else:
            head = key.split(":")[0]
            if ":" in key and head in t:  # a part of a key that is counted itself
                rows.append({"key": key, "seconds": sec, "kind": None, "part_of": head})
                continue
            kind = "gradient" if force_field else _SINGLE_POINT_KIND.get(head, "other")
            rows.append({"key": key, "seconds": sec, "kind": kind, "part_of": None})
        kinds[kind] += sec
        counted += sec
    notes = []
    kinds["unattributed"] = max(total - counted, 0.0)
    if counted - total > 1e-3 + 0.01 * total:
        notes.append(f"the named phases add up to {ms(counted - total)} more than the total")
    return {"total": total, "n_keys": len(t), "kinds": kinds, "rows": rows, "notes": notes, "raw": t}


# ------------------------------------------------------------------------------- the calculations

MAIN_CODE = '''import axtb, qcdata

mol = qcdata.Structure.open({open_args})    # an XYZ file: angstrom on disk, bohr in memory
inp = qcdata.ProgramInput(
    program="axtb", calctype="hessian", structure=mol,
    model={model},
    keywords={keywords},
)
out = axtb.compute(inp)    # energy, gradient, analytic Hessian, frequencies, IR intensities{and_orbitals}

vib = out.results.vibrational_analysis
print(out.results.energy)                               # Eh
print(vib.frequencies)                                  # cm^-1, one per normal mode (imaginary ones negative)
print(vib.ir_intensities)                               # km/mol
print(out.results.thermochemistry[0].total.gibbs)       # Eh: the energy plus the free-energy correction at 298.15 K
{orbital_line}print(out.execution.timings["total"])                   # seconds; the other keys are the phases
'''
ORBITAL_LINE = 'print(out.results.wavefunction.orbitals.energies_a)     # Eh; with output.orbitals also the coefficients\n'

MORE_CODE = '''def compute(calctype, method, **keywords):
    inp = qcdata.ProgramInput(program="axtb", calctype=calctype, structure=mol,
                              model={{"method": method}}, keywords={base})
    return axtb.compute(inp)

ff = compute("gradient", "gfnff")                    # the force field: energy and gradient
g = compute("gradient", "gfn2")                      # GFN2-xTB
gas = compute("energy", "gfn2")
water = compute("energy", "gfn2", solvent={{"name": "water"}})          # ALPB implicit solvent
print((water.results.energy - gas.results.energy) * 627.5095)          # kcal/mol
both = compute("energy", "gxtb-v2.0.1", solvent={{"name": "water", "correction": "gfn2"}})
print(both.record["composite"]["components"])        # g-xTB, the two GFN2-xTB energies, their difference
'''


def py_literal(obj) -> str:
    """A value as Python source with double-quoted strings, as the docs write them."""
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {py_literal(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ", ".join(py_literal(v) for v in obj) + "]"
    return json.dumps(obj) if isinstance(obj, str) else repr(obj)


def failure_text(exc) -> str:
    err = getattr(exc, "error", None)
    kind, code = getattr(err, "kind", None), getattr(err, "code", None)
    kind, code = getattr(kind, "value", kind), getattr(code, "value", code)
    head = type(exc).__name__ + (f" (kind {kind}" + (f", code {code})" if code else ")") if kind else "")
    return f"{head}: {exc}"


def fastest(run, repeat_below=0.5, runs=3):
    """Run a calculation and time it; one that takes under half a second is run three times.

    Returns (the result of the fastest run, its seconds, the number of runs). axtb repeats its
    results bit for bit on one machine and thread count, so the runs differ only in their time.
    """
    best, n = None, 0
    while n < runs:
        t0 = time.perf_counter()
        res = run()
        wall = time.perf_counter() - t0
        n += 1
        if best is None or wall < best[1]:
            best = (res, wall)
        if wall >= repeat_below:
            break
    return best[0], best[1], n


def ms(seconds: float) -> str:
    """Seconds as text: milliseconds below one second."""
    if seconds >= 0.9995:
        return f"{seconds:.2f} s"
    return f"{1000 * seconds:.0f} ms" if seconds >= 0.00995 else f"{1000 * seconds:.1f} ms"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="A short tour of axtb: one molecule with GFN-FF, GFN2-xTB and g-xTB, and one page of results.",
        epilog="Output: axtb_tour.html and axtb_tour.json in the current directory.",
    )
    ap.add_argument("--threads", type=int, default=None, metavar="N",
                    help="the most threads a calculation may use (default: the CPUs this process may use; axtb itself "
                         "runs an energy or gradient of a small molecule on one thread and a Hessian on all it is given)")
    ap.add_argument("--xyz", metavar="FILE", help="run the tour on your molecule (an XYZ file, angstrom)")
    ap.add_argument("--charge", type=int, default=None, help="with --xyz: the molecular charge (default 0)")
    ap.add_argument("--multiplicity", type=int, default=None, help="with --xyz: the spin multiplicity (default: 1 or 2 by the electron count)")
    ap.add_argument("--method", default=DEFAULT_METHOD,
                    help="the main method, whose orbitals and details the page shows: gxtb-v2.0.1, gfn2, gfnff or gxtb-v1.1 (default: %(default)s)")
    ap.add_argument("--relax", action="store_true",
                    help="with --xyz: relax the structure with each method before its Hessian (needs the package qcopt)")
    ap.add_argument("--from-html", metavar="FILE",
                    help="write axtb_tour.html again from the data embedded in an earlier page, without computing")
    args = ap.parse_args(argv)
    try:  # a terminal that cannot print a character gets a "?" instead of an exception
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    if args.from_html:
        try:
            with open(args.from_html, encoding="utf-8") as f:
                found = re.search(r'<script type="application/json" id="tour-data">(.*?)</script>', f.read(), re.S)
        except OSError as exc:
            say(f"axtb_tour: cannot read {args.from_html}: {exc}")
            return 2
        if not found:
            say(f"axtb_tour: {args.from_html} is not a page written by axtb_tour.py")
            return 2
        write_html(json.loads(found.group(1)), "axtb_tour.html")
        say("wrote axtb_tour.html from the data in " + args.from_html)
        return 0

    try:
        import numpy as np
        import axtb
        import qcdata
    except ImportError as exc:
        say(f"axtb_tour: cannot import {exc.name}: {exc}")
        say("Install axtb into this Python first:  python -m pip install axtb")
        say("(Python 3.11 or newer; the README lists the platforms with wheels)")
        return 1
    ProgramError = qcdata.ProgramError

    t_start = time.perf_counter()
    n_cpus, n_cores = cpus()
    if args.threads is not None and args.threads < 1:
        say("axtb_tour: --threads must be at least 1")
        return 2
    base_kw = {"threads": args.threads} if args.threads else {}

    # the molecule
    open_kw = {}
    if args.charge is not None:
        open_kw["charge"] = args.charge
    if args.multiplicity is not None:
        open_kw["multiplicity"] = args.multiplicity
    if args.xyz:
        if not os.path.isfile(args.xyz):
            say(f"axtb_tour: no such file: {args.xyz}")
            return 2
        name, source = os.path.splitext(os.path.basename(args.xyz))[0], "file"
        try:
            given = qcdata.Structure.open(args.xyz, **open_kw)
        except Exception as exc:  # qcdata's own message says what is wrong with the file
            say(f"axtb_tour: cannot read {args.xyz} as an XYZ file: {type(exc).__name__}: {exc}")
            return 2
    else:
        if open_kw:
            say("axtb_tour: --charge and --multiplicity need --xyz")
            return 2
        if args.relax:
            say("axtb_tour: --relax needs --xyz (the built-in caffeine structures are minima already)")
            return 2
        name, source = "caffeine", "built in"
        given = qcdata.Structure.from_xyz(CAFFEINE[DEFAULT_METHOD])
    natoms = len(given.symbols)
    if natoms < 2:
        say("axtb_tour: the tour needs a molecule of at least two atoms (one atom has no vibrations)")
        return 2

    def make_input(calctype, method, structure, **kw):
        return qcdata.ProgramInput(program="axtb", calctype=calctype, structure=structure, model={"method": method},
                                   keywords={**base_kw, **kw})

    # the main method, by axtb's own name for it (axtb plans a calculation before it runs it)
    try:
        main_id = axtb.program.plan(make_input("hessian", args.method, given))["record"]["method"]
    except ProgramError as exc:
        say("axtb_tour: axtb cannot run this calculation:")
        say("  " + failure_text(exc))
        return 1
    methods = list(METHODS)
    if main_id not in [m[0] for m in methods]:
        methods.append((main_id, LABELS.get(main_id, main_id), "scf"))
    main_label = LABELS.get(main_id, main_id)
    # a method that does not model this molecule (GFN-FF and an open shell) is left out; that is no failed step
    left_out = []
    for mid, label, _ in list(methods):
        if mid == main_id:
            continue
        try:
            axtb.program.plan(make_input("hessian", mid, given))
        except ProgramError as exc:
            code = getattr(getattr(exc, "error", None), "code", None)
            if getattr(code, "value", code) == "not_modeled":
                left_out.append({"method": label, "reason": failure_text(exc)})
                methods.remove((mid, label, _))

    relax = None
    if args.relax:
        try:
            import qcopt

            relax = qcopt
        except ImportError:
            say("axtb_tour: --relax needs the package qcopt in this Python:  python -m pip install qcopt")
            say("(in a uv environment:  uv pip install --python .venv/bin/python qcopt)")
            return 2

    say(f"axtb tour: {name} ({given.formula}, {natoms} atoms); main method {main_label}; axtb {axtb.__version__}")
    for item in left_out:
        say(f"{item['method']} is left out, it does not model this molecule: {item['reason']}")
    say("threads: " + (f"at most {args.threads} (--threads)" if args.threads else
                       f"axtb's choice among the {n_cpus} CPUs this process may use"
                       + (f" ({n_cores} physical cores)" if n_cores and n_cores != n_cpus else ""))
        + "; each line below says how many a calculation ran on")

    # ------------------------------------------------------------------------- the structures
    # Built in: each method at its own minimum. A file: the same geometry for every method, or,
    # with --relax, the minimum that qcopt finds with each method from that geometry.
    files, structures, geometry_note, relaxations = {}, {}, {}, {}
    failures = []
    for mid, label, _ in methods:
        if source == "built in":
            text = CAFFEINE.get(mid, CAFFEINE[DEFAULT_METHOD])
            structures[mid] = qcdata.Structure.from_xyz(text)
            geometry_note[mid] = ("the minimum of " + label if mid in CAFFEINE else
                                  "the minimum of " + LABELS[DEFAULT_METHOD] + " (the tour has none for " + label + ")")
            if mid == main_id:
                files[mid] = name + ".xyz"
                with open(files[mid], "w", encoding="utf-8") as f:
                    f.write(text)
                structures[mid] = qcdata.Structure.open(files[mid])
        elif relax is None:
            structures[mid], files[mid], geometry_note[mid] = given, args.xyz, "the geometry of the file"
    if relax is not None:
        say(f"relaxing the structure with each method (qcopt {relax.__version__} drives axtb, one session per method) ...")
        for mid, label, _ in methods:
            sub = {"program": "axtb", "model": {"method": mid}, "calctype": "gradient", "keywords": dict(base_kw)}
            t0 = time.perf_counter()
            try:
                opt = relax.compute(qcdata.ProgramInput(program="qcopt", calctype="optimization", structure=given, subprograms=[sub]))
            except Exception as exc:  # qcopt's and axtb's errors both end here; the method is then left out
                text = failure_text(exc)
                say(f"      {label}: FAILED: {text}")
                failures.append({"step": f"relaxation with {label}", "error": text})
                if mid == main_id:
                    say("axtb_tour: the main method's relaxation failed; run the tour without --relax to see the molecule as given")
                    return 1
                continue
            wall = time.perf_counter() - t0
            frames = opt.results.frames
            files[mid] = f"{name}.{mid}.xyz"
            with open(files[mid], "w", encoding="utf-8") as f:
                f.write(frames[-1].structure.to_xyz())
            structures[mid] = qcdata.Structure.open(files[mid])  # qcdata wrote the charge and multiplicity into the file
            geometry_note[mid] = "relaxed with " + label
            relaxations[mid] = {"steps": len(frames) - 1, "wall_s": wall, "file": files[mid],
                                "energy_change_eh": float(frames[-1].results.energy - frames[0].results.energy)}
            say(f"      {label}: {len(frames) - 1} steps in {ms(wall)}, E {frames[0].results.energy:.6f} -> "
                f"{frames[-1].results.energy:.6f} Eh; wrote {files[mid]}")

    # ------------------------------------------------------------------------- the calculations
    steps, results = [], {}
    todo = [m for m in methods if m[0] in structures]
    n_steps = 2 * len(todo) + sum(2 for m in todo if m[2] == "scf")
    counter = [0]

    def announce(text):
        counter[0] += 1
        say(f"[{counter[0]}/{n_steps}] {text} ...")

    def fail(title, exc, calctype, mid, keywords):
        text = failure_text(exc)
        say("      FAILED: " + text)
        say("      input: " + py_literal({"calctype": calctype, "model": {"method": mid}, "keywords": {**base_kw, **keywords}}))
        failures.append({"step": title, "error": text})

    def step(title, calctype, out, wall, runs):
        steps.append({"name": title, "calctype": calctype, "threads": out.execution.threads, "wall_s": wall, "runs": runs})

    open_args = json.dumps(files.get(main_id, name + ".xyz")) + ("" if relax else "".join(f", {k}={v}" for k, v in open_kw.items()))
    main_out, code = None, None
    for mid, label, kind in todo:
        mol = structures[mid]
        res = results[mid] = {"id": mid, "label": label, "kind": kind}

        # energy and gradient
        title = f"{label}: energy and gradient"
        announce(title)
        try:
            out, wall, runs = fastest(lambda: axtb.compute(make_input("gradient", mid, mol)))
        except ProgramError as exc:
            fail(title, exc, "gradient", mid, {})
            res["failure"] = failure_text(exc)
            if mid == main_id:
                say(f"      If this looks like a bug in axtb, please report it: {LINKS['issues']}")
                return 1
            counter[0] += 1 + 2 * (kind == "scf")
            continue
        step(title, "gradient", out, wall, runs)
        res["single_point"] = {"wall_s": wall, "runs": runs, "threads": out.execution.threads, "energy": float(out.results.energy),
                               "scf_iterations": out.results.scf_iterations,
                               "timings": attribute_timings(out.execution.timings, kind == "ff")}
        say(f"      done in {ms(wall)} on {out.execution.threads} thread{'s' if out.execution.threads != 1 else ''}: "
            f"E = {out.results.energy:.6f} Eh"
            + (f"; {out.results.scf_iterations} SCF iterations" if out.results.scf_iterations else ""))

        # Hessian and vibrational analysis; the main method's lines are the lines shown on the page
        title = f"{label}: analytic Hessian, frequencies, IR intensities, thermochemistry"
        hess_kw = {"output": {"orbitals": True}} if mid == main_id and kind == "scf" else {}
        announce(title + ("; orbitals" if hess_kw else ""))
        try:
            if mid == main_id:
                code = MAIN_CODE.format(open_args=open_args, model=py_literal({"method": mid}), keywords=py_literal({**base_kw, **hess_kw}),
                                        and_orbitals=", orbitals" if hess_kw else "", orbital_line=ORBITAL_LINE if hess_kw else "")

                def run_code():
                    scope: dict = {}
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(code, "<the code on the page>", "exec"), scope)  # noqa: S102
                    return scope["out"]

                out, wall, runs = fastest(run_code)
                main_out = out
            else:
                out, wall, runs = fastest(lambda: axtb.compute(make_input("hessian", mid, mol)))
        except ProgramError as exc:
            fail(title, exc, "hessian", mid, hess_kw)
            res["failure"] = failure_text(exc)
            if mid == main_id:
                say(f"      If this looks like a bug in axtb, please report it: {LINKS['issues']}")
                return 1
            counter[0] += 2 * (kind == "scf")
            continue
        step(title, "hessian", out, wall, runs)
        vib = out.results.vibrational_analysis
        freqs = np.asarray(vib.frequencies, dtype=float)
        has_ir = vib.ir_intensities is not None
        inten = np.asarray(vib.ir_intensities, dtype=float) if has_ir else np.zeros_like(freqs)
        n_imag, real = int(vib.n_imaginary()), freqs > 0
        strongest = int(np.argmax(np.where(real, inten, -1.0))) if has_ir and real.any() else int(np.argmax(real))
        thermo = (out.results.thermochemistry or [None])[0]
        grad = out.results.gradient
        res["hessian"] = {
            "wall_s": wall, "runs": runs, "threads": out.execution.threads, "energy": float(out.results.energy),
            "method": (out.record.get("hessian") or {}).get("method"),
            "max_gradient": float(np.abs(grad).max()) if grad is not None else None,
            "scf_iterations": out.results.scf_iterations,
            "timings": attribute_timings(out.execution.timings, kind == "ff"),
            "warnings": [getattr(w, "message", str(w)) for w in (out.warnings or [])],
        }
        res["nbf"] = out.results.calcinfo_nbasis
        res["dipole_debye"] = float(np.linalg.norm(out.results.dipole_moment)) * AU_TO_DEBYE if out.results.dipole_moment is not None else None
        res["charges_kind"] = out.results.atomic_charges_kind
        res["vibrations"] = {
            "frequencies": freqs.tolist(), "has_ir": bool(has_ir), "ir_intensities": inten.tolist(),
            "reduced_masses": np.asarray(vib.reduced_masses, float).tolist() if vib.reduced_masses is not None else None,
            "strongest": strongest, "n_imaginary": n_imag,
            "point_group": vib.point_group, "rotor_type": getattr(vib.rotor_type, "value", vib.rotor_type),
            "zero_point_energy": getattr(thermo, "zero_point_energy", None),
            "temperature": getattr(thermo, "temperature", None),
            "gibbs_energy": getattr(getattr(thermo, "total", None), "gibbs", None),
            "entropy_model": getattr(getattr(thermo, "entropy_model", None), "value", None),
        }
        res["_modes"] = np.asarray(vib.normal_modes_cartesian, dtype=float)
        if kind == "scf" and out.results.wavefunction is not None:
            try:
                lv = orbital_levels(out.results.wavefunction)
                res["gap_ev"], res["homo_ev"], res["lumo_ev"], res["orbital_spin"] = lv["gap_ev"], lv["homo_ev"], lv["lumo_ev"], lv["spin"]
            except Exception as exc:  # the levels are a courtesy here; the orbitals section reports its own problems
                res["gap_ev"] = None
                say(f"      note: no orbital levels ({type(exc).__name__}: {exc})")
        say(f"      done in {ms(wall)} on {out.execution.threads} thread{'s' if out.execution.threads != 1 else ''}: "
            f"{len(freqs)} frequencies from {freqs.min():.0f} to {freqs.max():.0f} cm-1"
            + (f"; {n_imag} imaginary" if n_imag else "")
            + (f"; strongest IR band {freqs[strongest]:.0f} cm-1 ({inten[strongest]:.0f} km/mol)" if has_ir else "; no IR intensities"))
        if res["hessian"]["max_gradient"] is not None and res["hessian"]["max_gradient"] > 1e-3:
            say(f"      note: the largest gradient component is {res['hessian']['max_gradient']:.1e} Eh/bohr: this geometry is not a "
                f"stationary point of {label}" + ("" if relax or source == "built in" else " (--relax relaxes it with each method first)"))

        # in water
        if kind != "scf":
            continue
        gfn2 = mid == "gfn2"
        water_kw = {"solvent": {"name": "water"} if gfn2 else {"name": "water", "correction": "gfn2"}}
        title = f"{label}: energy in the gas phase"
        announce(title)
        try:
            gas, wall_gas, runs_gas = fastest(lambda: axtb.compute(make_input("energy", mid, mol)))
        except ProgramError as exc:
            fail(title, exc, "energy", mid, {})
            counter[0] += 1
            continue
        step(title, "energy", gas, wall_gas, runs_gas)
        say(f"      done in {ms(wall_gas)}: E = {gas.results.energy:.6f} Eh")
        title = f"{label}: energy in water (" + ("ALPB implicit solvent" if gfn2 else "with GFN2-xTB's ALPB solvation energy") + ")"
        announce(title)
        try:
            wet, wall_wet, runs_wet = fastest(lambda: axtb.compute(make_input("energy", mid, mol, **water_kw)))
        except ProgramError as exc:
            fail(title, exc, "energy", mid, water_kw)
            continue
        step(title, "energy", wet, wall_wet, runs_wet)
        composite = wet.record.get("composite") or {}
        st = (wet.resolved.settings or {}).get("solvent") or {}
        res["water"] = {
            "solvent": st.get("name", "water"), "model": st.get("model"), "state": st.get("state"), "correction": st.get("correction"),
            "gas_energy": float(gas.results.energy), "energy": float(wet.results.energy),
            "delta_kcal_mol": float(wet.results.energy - gas.results.energy) * EH_TO_KCAL,
            "gas_wall_s": wall_gas, "wall_s": wall_wet, "threads": wet.execution.threads,
            "components": composite.get("components"), "definition": (composite.get("definition") if isinstance(composite.get("definition"), str) else None),
            "keywords": water_kw,
        }
        say(f"      done in {ms(wall_wet)}: E = {wet.results.energy:.6f} Eh; "
            f"in water minus gas phase: {res['water']['delta_kcal_mol']:.2f} kcal/mol")

    # ------------------------------------------------------------------------- the data of the page
    out = main_out
    main = results[main_id]
    mol = structures[main_id]
    symbols = [str(s) for s in mol.symbols]
    xyz = np.asarray(mol.geometry_angstrom, dtype=float)
    center, axes = display_frame(xyz)
    bonds = find_bonds(symbols, xyz)

    # every method's geometry and modes in the main method's frame
    for mid, res in results.items():
        if "vibrations" not in res:
            res.pop("_modes", None)
            continue
        own = np.asarray(structures[mid].geometry_angstrom, dtype=float)
        rot, shift, rmsd = superpose(own, xyz) if mid != main_id else (np.eye(3), np.zeros(3), 0.0)
        placed = own @ rot.T + shift
        modes = res.pop("_modes") @ rot.T
        res["geometry_angstrom"] = placed.round(6).tolist()
        res["geometry_note"] = geometry_note[mid]
        res["rmsd_to_main_angstrom"] = rmsd
        heavy = [i for i, s in enumerate(symbols) if s != "H"]
        res["rmsd_heavy_to_main_angstrom"] = float(np.sqrt(((placed - xyz)[heavy] ** 2).sum(axis=1).mean())) if heavy else None
        res["xyz_file"] = files.get(mid)
        res["relaxation"] = relaxations.get(mid)
        res["vibrations"]["normal_modes_cartesian"] = modes.round(5).tolist()
        res["vibrations"]["mode_notes"] = describe_modes(symbols, placed, bonds, modes)

    # the orbitals around the HOMO-LUMO gap, on a grid in the page's viewing frame
    orbitals, by_name = None, {}
    if main["kind"] == "scf":
        t0 = time.perf_counter()
        try:
            orbitals = frontier_orbitals(out.results.wavefunction, np.asarray(mol.geometry, dtype=float), center, axes)
        except Exception as exc:  # the page then says that the orbitals are missing, and why
            failures.append({"step": "orbitals on a grid", "error": f"{type(exc).__name__}: {exc}"})
            say(f"orbitals: FAILED to put them on a grid: {type(exc).__name__}: {exc}")
        if orbitals:
            orbitals["wall_s"] = time.perf_counter() - t0
            by_name = {o["name"]: o for o in orbitals["ladder"]}
            ck, gn = orbitals["checks"], orbitals["grid"]["n"]
            say(f"orbitals of {main_label}: HOMO {by_name['HOMO']['energy_ev']:.2f} eV"
                + (f", LUMO {by_name['LUMO']['energy_ev']:.2f} eV, gap {orbitals['gap_ev']:.2f} eV" if orbitals["gap_ev"] is not None else ""))
            say(f"      on a {gn[0]} x {gn[1]} x {gn[2]} grid ({ms(orbitals['wall_s'])}): integral of |psi|^2 "
                f"{min(ck['norms_on_grid']):.3f} to {max(ck['norms_on_grid']):.3f} (1 is exact)"
                + (f", HOMO-LUMO overlap {ck['homo_lumo_overlap_on_grid']:.4f} (0 is exact)" if ck["homo_lumo_overlap_on_grid"] is not None else ""))
            if any(abs(v - 1.0) > 0.05 for v in ck["norms_on_grid"]):
                say("      note: an orbital's integral on the grid is more than 5% from 1: the box or the grid is too coarse "
                    "for it, and its surface on the page may be cut off or rough")

    V, H = main["vibrations"], main["hessian"]
    compute_s = sum(s["wall_s"] for s in steps)
    order = [m[0] for m in methods if m[0] in results]

    def brief(res):  # one method's line of the summary
        if "vibrations" not in res:
            return {"failed": res.get("failure", "no result")}
        v, w = res["vibrations"], res.get("water")
        return {
            "energy_eh": res["hessian"]["energy"], "geometry": res["geometry_note"],
            "energy_and_gradient_s": res["single_point"]["wall_s"], "energy_and_gradient_threads": res["single_point"]["threads"],
            "hessian_s": res["hessian"]["wall_s"], "hessian_threads": res["hessian"]["threads"], "hessian_method": res["hessian"]["method"],
            "n_imaginary": v["n_imaginary"], "lowest_frequency_cm1": min(v["frequencies"]),
            "strongest_ir_band_cm1": v["frequencies"][v["strongest"]] if v["has_ir"] else None,
            "strongest_ir_intensity_km_mol": v["ir_intensities"][v["strongest"]] if v["has_ir"] else None,
            "zero_point_energy_eh": v["zero_point_energy"], "homo_lumo_gap_ev": res.get("gap_ev"),
            "max_gradient_eh_bohr": res["hessian"]["max_gradient"],
            "solvation_energy_water_kcal_mol": w["delta_kcal_mol"] if w else None,
            "hessian_seconds_by_kind": {k: v for k, v in res["hessian"]["timings"]["kinds"].items() if v > 0},
        }

    summary = {
        "molecule": f"{name} ({mol.formula})", "main_method": main_label,
        "threads": args.threads if args.threads else f"axtb's choice among {n_cpus} CPUs",
        "energy_eh": H["energy"],
        "vibrational_analysis_s": H["wall_s"], "vibrational_analysis_threads": H["threads"],
        "n_frequencies": len(V["frequencies"]), "n_imaginary": V["n_imaginary"],
        "lowest_frequency_cm1": min(V["frequencies"]), "highest_frequency_cm1": max(V["frequencies"]),
        "strongest_ir_band_cm1": V["frequencies"][V["strongest"]] if V["has_ir"] else None,
        "strongest_ir_intensity_km_mol": V["ir_intensities"][V["strongest"]] if V["has_ir"] else None,
        "zero_point_energy_eh": V["zero_point_energy"], "gibbs_energy_eh": V["gibbs_energy"],
        "homo_lumo_gap_ev": orbitals["gap_ev"] if orbitals else None,
        "homo_ev": by_name["HOMO"]["energy_ev"] if orbitals else None,
        "lumo_ev": by_name["LUMO"]["energy_ev"] if orbitals and "LUMO" in by_name else None,
        "solvation_energy_water_kcal_mol": main["water"]["delta_kcal_mol"] if main.get("water") else None,
        "methods": {results[m]["label"]: brief(results[m]) for m in order},
        "compute_s": compute_s,
        "note": "each time is the fastest of `runs` runs (a calculation under half a second is run three times)",
        "steps": steps,
        "left_out": left_out,
        "failures": failures,
    }
    data = {
        "summary": summary,
        "tour": {
            "version": TOUR_VERSION, "threads": args.threads, "relaxed": bool(relax),
            "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "command": "python axtb_tour.py" + "".join(" " + a for a in (sys.argv[1:] if argv is None else argv)),
            "compute_s": compute_s, "n_calculations": len(steps), "n_runs": sum(s["runs"] for s in steps),
        },
        "versions": {
            "axtb": axtb.__version__, "numerics": out.record.get("numerics"), "qcdata": qcdata.__version__,
            "qcopt": relax.__version__ if relax else None, "numpy": np.__version__, "python": platform.python_version(),
        },
        "machine": {
            "cpu_model": cpu_model(), "cpus_available": n_cpus, "physical_cores_available": n_cores,
            "os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()).strip(),
        },
        "model": {"method": main_id, "label": main_label},
        "molecule": {
            "name": name, "formula": mol.formula, "source": source, "xyz_file": files.get(main_id),
            "charge": int(mol.charge), "multiplicity": int(mol.multiplicity), "natoms": natoms,
            "symbols": symbols, "geometry_angstrom": xyz.round(8).tolist(), "bonds": bonds,
            "display_center": center.round(8).tolist(), "display_axes": axes.round(8).tolist(),
        },
        "main": main_id,
        "methods": [results[m] for m in order],
        "kinds": [{"id": k, "label": lab, "what": what} for k, lab, what in KINDS],
        "orbitals": orbitals,
        "conventions": (out.resolved.settings or {}).get("conventions"),
        "failures": failures,
        "code": code,
        "code_more": MORE_CODE.format(base="{" + "".join(f"{json.dumps(k)}: {py_literal(v)}, " for k, v in base_kw.items()) + "**keywords}"
                                      if base_kw else "keywords"),
        "links": LINKS,
    }

    write_json(data, "axtb_tour.json")
    write_html(data, "axtb_tour.html")
    wall = time.perf_counter() - t_start

    say()
    say(f"wrote axtb_tour.html and axtb_tour.json ({wall:.1f} s in all; the {len(steps)} calculations take {ms(compute_s)} in axtb, "
        "counting the fastest run of each)")
    say("summary")
    say(f"  energy                      {H['energy']:.6f} Eh ({main_label}" + (f", {main['nbf']} basis functions" if main.get("nbf") else "") + ")")
    say(f"  vibrational analysis        {ms(H['wall_s'])} on {H['threads']} thread{'s' if H['threads'] != 1 else ''} for {len(V['frequencies'])} frequencies"
        + (" and IR intensities" if V["has_ir"] else "") + (f"; {V['n_imaginary']} imaginary" if V["n_imaginary"] else "; none imaginary"))
    if V["has_ir"]:
        say(f"  strongest IR band           {V['frequencies'][V['strongest']]:.0f} cm-1 ({V['ir_intensities'][V['strongest']]:.0f} km/mol); "
            f"lowest mode {min(V['frequencies']):.0f} cm-1")
    if orbitals and orbitals["gap_ev"] is not None:
        say(f"  HOMO-LUMO gap               {orbitals['gap_ev']:.2f} eV (HOMO {by_name['HOMO']['energy_ev']:.2f} eV, LUMO {by_name['LUMO']['energy_ev']:.2f} eV)")
    for m in order:
        res = results[m]
        if "vibrations" not in res:
            say(f"  {res['label']:<27} FAILED: {res.get('failure', 'no result')}")
            continue
        w = res.get("water")
        say(f"  {res['label']:<27} energy and gradient {ms(res['single_point']['wall_s'])} ({res['single_point']['threads']} thr), "
            f"Hessian {ms(res['hessian']['wall_s'])} ({res['hessian']['threads']} thr)"
            + (f", {res['vibrations']['n_imaginary']} imaginary" if res["vibrations"]["n_imaginary"] else "")
            + (f"; in water {w['delta_kcal_mol']:.2f} kcal/mol" if w else ""))
    kinds = H["timings"]["kinds"]
    say(f"  where the time went in the {main_label} Hessian call ({ms(H['timings']['total'])})  "
        + ", ".join(f"{lab.lower()} {ms(kinds[k])}" for k, lab, _ in KINDS if kinds.get(k, 0.0) >= 0.00005))
    if failures:
        say(f"  {len(failures)} step(s) failed; the page says which. Problems and feature requests: {LINKS['issues']}")
    say("the page is at " + os.path.abspath("axtb_tour.html"))
    return 3 if failures else 0


def write_json(data: dict, path: str) -> None:
    if data.get("orbitals"):  # the orbital values on the grid stay in the page: they would fill this file with base64
        slim = [{**o, "values_b64_int8_sqrt": None} for o in data["orbitals"]["shown"]]
        data = {**data, "orbitals": {**data["orbitals"], "shown": slim,
                                     "note": "the values of the orbitals on the grid are embedded in axtb_tour.html only"}}
    text = json.dumps(data, indent=1)
    # keep lists of numbers on one line
    text = re.sub(r"\[\s+((?:-?[\d.eE+-]+|true|false|null)(?:,\s+(?:-?[\d.eE+-]+|true|false|null))*)\s+\]",
                  lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def write_html(data: dict, path: str) -> None:
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")  # no "</script>" inside the page's data
    title = f"axtb tour: {data['molecule']['name']}"
    title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    page = (PAGE.replace("__TITLE__", title)
            .replace("__3DMOL_SRC__", THREEDMOL["src"]).replace("__3DMOL_SRI__", THREEDMOL["integrity"])
            .replace("__DATA__", blob))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="axtb_tour.py">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light dark;
  --bg: #f6f5f1; --card: #ffffff; --soft: #f1f0eb; --ink: #0b0b0b; --ink2: #52514e; --muted: #6f6e68;
  --line: #e1e0d9; --axis: #c3c2b7; --accent: #6250d6; --accent-soft: rgba(98, 80, 214, .12);
  --k-setup: #8f8e87; --k-scf: #2a78d6; --k-gradient: #1baf7a; --k-reference: #eda100; --k-response: #eb6834; --k-explicit: #9a3c14;
  --k-other: #b08fd0; --k-na: #b9b7ae; --m0: #d08c00; --m1: #2a78d6; --m2: #14966a; --m3: #d9532b; --orb-plus: #2a78d6; --orb-minus: #e34948; --bad: #d03b3b; --bond: #77766f; --atom-edge: rgba(11, 11, 11, .55);
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f0f0e; --card: #1a1a19; --soft: #242422; --ink: #f0efec; --ink2: #c3c2b7; --muted: #9a9992;
    --line: #2c2c2a; --axis: #45453f; --accent: #9085e9; --accent-soft: rgba(144, 133, 233, .18);
    --k-setup: #77766f; --k-scf: #3987e5; --k-gradient: #199e70; --k-reference: #c98500; --k-response: #d95926; --k-explicit: #a4532c;
    --k-other: #9b7fc0; --k-na: #5a5953; --m0: #e0a11a; --m1: #5b9cec; --m2: #2fb88a; --m3: #ef7a55; --orb-plus: #3987e5; --orb-minus: #e66767; --bond: #a3a29a; --atom-edge: rgba(0, 0, 0, .7);
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.55 var(--sans); }
main { max-width: 1060px; margin: 0 auto; padding: 36px 16px 72px; }
h1 { font-size: clamp(1.7rem, 4.4vw, 2.6rem); line-height: 1.14; letter-spacing: -.015em; font-weight: 680; margin: 6px 0 14px; }
h2 { font-size: 1.4rem; line-height: 1.25; letter-spacing: -.01em; margin: 0 0 10px; }
h3 { font-size: 1rem; margin: 26px 0 8px; }
p { margin: 0 0 12px; max-width: 46rem; }
a { color: var(--accent); text-underline-offset: 2px; }
code, pre { font-family: var(--mono); font-size: .9em; }
p code, li code, td code, figcaption code { background: var(--soft); border-radius: 5px; padding: 1px 5px; overflow-wrap: anywhere; }
section { margin-top: 60px; }
.eyebrow { font-size: .8rem; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); margin: 0; }
.lede { font-size: 1.08rem; color: var(--ink2); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px; margin: 0; min-width: 0; }
.tiles { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; margin-top: 22px; }
.tiles > .tile { grid-column: span 2; }
.tiles > .tile:nth-child(-n+2) { grid-column: span 3; }  /* five tiles: two in the first row, three in the second */
@media (max-width: 640px) { .tiles > .tile, .tiles > .tile:nth-child(-n+2) { grid-column: span 3; } .tiles > .tile:first-child { grid-column: 1 / -1; } }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 13px 16px 14px; min-width: 0; }
.tile .lab { font-size: .8rem; color: var(--muted); }
.tile .val { font-size: 1.36rem; font-weight: 650; letter-spacing: -.01em; line-height: 1.25; margin: 2px 0; }
.tile .val small { font-size: .62em; font-weight: 500; color: var(--ink2); letter-spacing: 0; }
.tile .sub { font-size: .8rem; color: var(--ink2); line-height: 1.4; overflow-wrap: anywhere; }
.alert { border-left: 3px solid var(--k-reference); background: var(--card); border-radius: 8px; padding: 10px 14px; margin: 14px 0 0; max-width: 46rem; font-size: .95rem; }
.alert.bad { border-left-color: var(--bad); }
.split { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 16px; margin-top: 18px; align-items: start; }
@media (max-width: 820px) { .split { grid-template-columns: minmax(0, 1fr); } }
.split.wide-first { grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); }
@media (max-width: 820px) { .split.wide-first { grid-template-columns: minmax(0, 1fr); } }
.pick { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.pick button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.ladder svg { display: block; width: 100%; height: auto; }
.ladder text { font: 12px var(--sans); fill: var(--muted); font-variant-numeric: tabular-nums; }
.ladder .axis { stroke: var(--axis); stroke-width: 1; }
.ladder .lvl { stroke: var(--ink2); stroke-width: 2.5; stroke-linecap: round; }
.ladder .lvl.empty { stroke: var(--axis); }
.ladder .lead { stroke: var(--axis); stroke-width: 1; }
.ladder .el { fill: var(--ink2); }
.ladder .name { fill: var(--muted); }
.ladder .can .name { fill: var(--ink); font-weight: 600; }
.ladder .on .lvl { stroke: var(--accent); stroke-width: 4; }
.ladder .on .el { fill: var(--accent); }
.ladder .on .name { fill: var(--accent); }
.ladder .gap { stroke: var(--ink2); stroke-width: 1; }
.ladder .gaptext { fill: var(--ink); font-weight: 650; }
.ladder .hit { fill: transparent; }
.ladder .can .hit { cursor: pointer; }
.figtitle { font-weight: 600; font-size: .95rem; margin: 0 0 10px; }
.figtitle.second { margin-top: 24px; }
figcaption, .caption { font-size: .92rem; color: var(--ink2); margin-top: 10px; }
.fine { font-size: .8rem; color: var(--muted); margin: 8px 0 0; }
.viewer { position: relative; width: 100%; aspect-ratio: 1 / .88; min-height: 260px; border-radius: 10px; overflow: hidden; cursor: grab; touch-action: pan-y; user-select: none; -webkit-user-select: none; }
.viewer:active { cursor: grabbing; }
.viewer.wide { aspect-ratio: 3 / 2; }
.viewer svg.mol, .viewer .glbox { position: absolute; inset: 0; width: 100%; height: 100%; }
.mol .bo { stroke: var(--card); stroke-linecap: butt; }
.mol .bi { stroke: var(--bond); stroke-linecap: butt; }
.mol .at { stroke: var(--atom-edge); }
.mol .ar { stroke: var(--accent); fill: var(--accent); stroke-linecap: round; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
button, select { font: inherit; font-size: .9rem; color: var(--ink); background: var(--soft); border: 1px solid var(--line); border-radius: 8px; padding: 6px 11px; cursor: pointer; }
select { max-width: 100%; min-width: 0; flex: 1 1 9rem; }
button:hover, select:hover { border-color: var(--axis); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
label.range { display: inline-flex; align-items: center; gap: 8px; font-size: .86rem; color: var(--ink2); }
input[type=range] { accent-color: var(--accent); width: 110px; }
.spectrum { width: 100%; border-radius: 8px; }
.spectrum svg { display: block; width: 100%; height: auto; touch-action: pan-y; }
.spectrum text { font: 11.5px var(--sans); fill: var(--muted); font-variant-numeric: tabular-nums; }
.spectrum .grid { stroke: var(--line); stroke-width: 1; }
.spectrum .axis { stroke: var(--axis); stroke-width: 1; }
.spectrum .area { opacity: .1; }
.spectrum .curve { fill: none; stroke-width: 2.25; stroke-linejoin: round; stroke-linecap: round; }
.spectrum .curve.off { stroke-width: 1.25; opacity: .7; }
.spectrum .stick { stroke-width: 1.25; opacity: .6; }
.spectrum .sel line { stroke: var(--ink); stroke-width: 1.5; }
.spectrum .sel circle { fill: var(--ink); stroke: var(--card); stroke-width: 2; }
.spectrum .sel text { fill: var(--ink); font-weight: 650; font-size: 12px; }
.spectrum .sel rect { fill: var(--card); }
.spectrum .hov line { stroke: var(--ink2); stroke-width: 1; }
.spectrum .hov circle { fill: var(--ink); stroke: var(--card); stroke-width: 2; }
.spectrum .hit { fill: transparent; cursor: pointer; }
details { margin-top: 16px; }
summary { cursor: pointer; color: var(--accent); font-size: .95rem; }
.tablewrap { overflow-x: auto; margin-top: 10px; background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
table { border-collapse: collapse; width: 100%; font-size: .88rem; }
th, td { text-align: left; padding: 7px 12px; vertical-align: top; }
th { color: var(--muted); font-weight: 500; font-size: .8rem; white-space: nowrap; }
td { border-top: 1px solid var(--line); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.on td { background: var(--accent-soft); }
#keys-table td code { white-space: nowrap; overflow-wrap: normal; }
#compare th.n { color: var(--ink); font-weight: 650; white-space: nowrap; }
#compare .main { background: var(--accent-soft); }
@media (max-width: 640px) {
  #compare th, #compare td { padding: 6px 7px; font-size: .78rem; }
  #compare td.n, #compare th.n { white-space: normal; }
}
@media (max-width: 640px) {
  #also thead { display: none; }
  #also table, #also tbody { display: block; }
  #also tr { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 12px; padding: 9px 12px; border-top: 1px solid var(--line); }
  #also tr:first-child { border-top: 0; }
  #also td { border: 0; padding: 0; }
  #also td.n { white-space: normal; overflow-wrap: anywhere; margin-left: auto; }
  #also td:nth-child(3) { flex: 1 1 100%; }
}
td button { padding: 1px 9px; font-size: .84rem; font-variant-numeric: tabular-nums; }
.sw { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 7px; vertical-align: -1px; }
.k-setup { background: var(--k-setup); } .k-scf { background: var(--k-scf); } .k-gradient { background: var(--k-gradient); }
.k-reference { background: var(--k-reference); } .k-response { background: var(--k-response); } .k-explicit { background: var(--k-explicit); }
.k-other { background: var(--k-other); }
.m0 { background: var(--m0); } .m1 { background: var(--m1); } .m2 { background: var(--m2); } .m3 { background: var(--m3); }
.pick button .sw { margin-right: 6px; }
.pick button[aria-pressed="true"] .sw { box-shadow: 0 0 0 1.5px #fff; }
.pickrow { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; margin: 0 0 8px; font-size: .86rem; color: var(--ink2); }
.times svg { display: block; width: 100%; height: auto; }
.times text { font: 12px var(--sans); fill: var(--muted); font-variant-numeric: tabular-nums; }
.times .grid { stroke: var(--line); stroke-width: 1; }
.times .axis { stroke: var(--axis); stroke-width: 1; }
.times .name { fill: var(--ink); font-weight: 600; font-size: 13px; }
.times .val { fill: var(--ink); font-weight: 600; }
.times .link { stroke-width: 2; opacity: .45; }
.k-unattributed { background: repeating-linear-gradient(135deg, var(--k-na) 0 2px, transparent 2px 5px); box-shadow: inset 0 0 0 1px var(--k-na); }
.tbar { display: flex; gap: 2px; width: 100%; }
.tbar .seg { min-width: 3px; border-radius: 4px; cursor: default; }
.tbar.tall { height: 28px; }
.tbar.tall .seg { display: flex; align-items: center; font-size: 12px; font-weight: 650; color: #fff; overflow: hidden; white-space: nowrap; }
.tbar.tall .seg.lab { padding-left: 8px; }
.tbar.tall .seg.k-reference, .tbar.tall .seg.k-other { color: #0b0b0b; }
.tbar .seg:hover, .tbar .seg:focus-visible { filter: brightness(1.12); outline: 2px solid var(--ink); outline-offset: 1px; }
.legend { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 6px 22px; margin-top: 14px; font-size: .9rem; }
.legend .item { display: grid; grid-template-columns: auto 1fr; gap: 0 8px; align-items: baseline; }
.legend .item .sw { margin: 0; align-self: center; }
.legend .v { font-variant-numeric: tabular-nums; font-weight: 600; }
.legend .p { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 3.2em; text-align: right; }
.legend .w { grid-column: 2 / -1; font-size: .78rem; color: var(--muted); line-height: 1.35; margin-bottom: 4px; }
.legend { align-items: start; }
.stage { display: grid; grid-template-columns: minmax(0, 15rem) minmax(0, 1fr) 4.6rem; gap: 4px 14px; align-items: center; padding: 7px 0; border-top: 1px solid var(--line); font-size: .9rem; }
.stage:first-child { border-top: 0; }
.stage .name small { color: var(--muted); font-size: .82rem; }
.stage .s { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; white-space: nowrap; }
.stage .tbar { height: 22px; }
.stage .tbar .seg { display: flex; align-items: center; font-size: 11.5px; font-weight: 650; color: #fff; overflow: hidden; white-space: nowrap; }
.stage .tbar .seg.lab { padding-left: 6px; }
.stage .tbar .seg.k-reference, .stage .tbar .seg.k-other { color: #0b0b0b; }
.stage .tbar .seg.k-unattributed { color: var(--ink); }
.stage .tbar .seg.k-unattributed span { background: var(--card); border-radius: 3px; padding: 0 4px; margin-left: -4px; }
@media (max-width: 640px) { .stage { grid-template-columns: minmax(0, 1fr) 4.6rem; } .stage .name { grid-column: 1 / -1; } }
.kv { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 0 18px; font-size: .95rem; }
.kv > div { padding: 8px 0; border-top: 1px solid var(--line); }
.kv > div:nth-child(-n+3) { border-top: 0; }
.kv .head { grid-column: 1 / -1; font-weight: 650; padding-top: 14px; }
.kv .head small { font-weight: 400; color: var(--muted); }
.kv .head + div, .kv .head + div + div, .kv .head + div + div + div { border-top: 0; padding-top: 2px; }
.kv .n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.kv .big { font-weight: 650; font-size: 1.1rem; }
.kv .t { color: var(--ink2); font-size: .86rem; }
.codebox { position: relative; }
pre { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; overflow-x: auto; line-height: 1.55; margin: 0 0 12px; font-size: 13.5px; tab-size: 4; }
pre .c { color: var(--muted); }
#copy { position: absolute; top: 9px; right: 9px; font-size: .78rem; padding: 3px 9px; }
ul { padding-left: 1.15rem; max-width: 46rem; margin: 0 0 14px; }
li { margin: 0 0 9px; }
footer { margin-top: 64px; padding-top: 16px; border-top: 1px solid var(--line); font-size: .8rem; color: var(--muted); }
footer p { max-width: none; margin-bottom: 6px; }
.tip { position: fixed; z-index: 20; pointer-events: none; background: var(--ink); color: var(--card); padding: 6px 10px; border-radius: 8px; font-size: 12.5px; line-height: 1.4; max-width: 300px; box-shadow: 0 4px 18px rgba(0, 0, 0, .22); }
.tip b { font-weight: 650; font-size: 13.5px; }
.tip span { opacity: .82; }
@media print { body { background: #fff; } .controls, #copy, .tip { display: none; } section { break-inside: avoid; } }
</style>
</head>
<body>
<main>
<header>
  <p class="eyebrow" id="eyebrow"></p>
  <h1 id="title"></h1>
  <p class="lede" id="lede"></p>
  <div class="tiles" id="tiles"></div>
  <div id="alerts"></div>
</header>

<section id="vibrations">
  <h2>The vibrations</h2>
  <p id="vib-intro"></p>
  <div class="split">
    <figure class="card">
      <div class="viewer" id="viewer"></div>
      <div class="controls">
        <button type="button" id="prev" aria-label="Previous mode" title="Previous mode">&larr;</button>
        <select id="mode-select" aria-label="Normal mode"></select>
        <button type="button" id="next" aria-label="Next mode" title="Next mode">&rarr;</button>
        <button type="button" id="play"></button>
        <label class="range">Amplitude <input type="range" id="amp" min="0.1" max="0.8" step="0.05" value="0.35"></label>
      </div>
      <figcaption id="mode-caption"></figcaption>
      <p class="fine" id="viewer-note"></p>
    </figure>
    <figure class="card">
      <div class="figtitle" id="spec-title"></div>
      <div class="pickrow"><span id="pick-label"></span><div class="pick" id="method-buttons" role="group" aria-label="Method"></div></div>
      <div class="spectrum" id="spectrum" tabindex="0" role="group"></div>
      <div class="controls">
        <label class="range">Line width <input type="range" id="fwhm" min="4" max="60" step="2" value="20"> <output id="fwhm-out"></output></label>
      </div>
      <figcaption id="spec-caption"></figcaption>
    </figure>
  </div>
  <details><summary id="modes-summary"></summary><div class="tablewrap" id="mode-table"></div></details>
  <h3>Also in the same result</h3>
  <p id="also-intro"></p>
  <div class="tablewrap" id="also"></div>
</section>

<section id="methods">
  <h2 id="methods-title"></h2>
  <p id="methods-intro"></p>
  <figure class="card">
    <div class="figtitle" id="times-title"></div>
    <div class="times" id="times"></div>
    <figcaption id="times-caption"></figcaption>
  </figure>
  <div class="tablewrap" id="compare" style="margin-top:16px"></div>
  <p class="fine" id="compare-note"></p>
</section>

<section id="orbitals">
  <h2>The frontier orbitals</h2>
  <p id="orb-intro"></p>
  <div class="split wide-first" id="orb-split">
    <figure class="card">
      <div class="viewer wide" id="orb-viewer"></div>
      <div class="controls">
        <div class="pick" id="orb-buttons" role="group" aria-label="Orbital"></div>
        <label class="range">Surface <input type="range" id="orb-share" min="40" max="90" step="5" value="75"> <output id="orb-share-out"></output></label>
      </div>
      <figcaption id="orb-caption"></figcaption>
      <p class="fine" id="orb-note"></p>
    </figure>
    <figure class="card">
      <div class="figtitle" id="ladder-title"></div>
      <div class="ladder" id="ladder"></div>
      <figcaption id="ladder-caption"></figcaption>
    </figure>
  </div>
</section>

<section id="time">
  <h2>Where the time went</h2>
  <p id="time-intro"></p>
  <figure class="card">
    <div class="figtitle" id="time-title"></div>
    <div id="stagebars"></div>
    <div class="legend" id="legend"></div>
  </figure>
  <p id="time-groups" style="margin-top:14px"></p>
  <details><summary id="keys-summary"></summary><div class="tablewrap" id="keys-table"></div></details>
</section>

<section id="water">
  <h2>In water</h2>
  <p id="water-intro"></p>
  <div class="card" id="water-card"></div>
  <p id="water-note" style="margin-top:14px"></p>
</section>

<section id="code">
  <h2>The code</h2>
  <p id="code-intro"></p>
  <div class="codebox"><button type="button" id="copy">Copy</button><pre><code id="code-main"></code></pre></div>
  <p id="code-more"></p>
  <pre><code id="code-rest"></code></pre>
</section>

<section id="try-next">
  <h2>What to try next</h2>
  <ul id="next-list"></ul>
  <p id="limits"></p>
</section>

<footer id="footer"></footer>
</main>
<div class="tip" id="tip" hidden></div>
<noscript><p style="padding:16px">This page draws its figures with JavaScript. The numbers are also in axtb_tour.json, next to this file.</p></noscript>
<script type="application/json" id="tour-data">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("tour-data").textContent);
const M = D.molecule, K = D.links;
const MS = D.methods.filter((m) => m.vibrations), MAIN = D.methods.find((m) => m.id === D.main);   // the methods that have results; the page's main one
const V = MAIN.vibrations, HS = MAIN.hessian;
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const mq = (q) => !!(window.matchMedia && window.matchMedia(q).matches);
const reduceMotion = mq("(prefers-reduced-motion: reduce)"), coarse = mq("(pointer: coarse)");
const HOWTO = coarse ? "Drag sideways to rotate." : "Drag to rotate; hold Ctrl and scroll to zoom.";
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---------------------------------------------------------------- small helpers
function fill(e, attrs, kids) {
  for (const k in attrs || {}) {
    const v = attrs[k];
    if (v === null || v === undefined || v === false) continue;
    if (k === "text") e.textContent = v;
    else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids) if (c !== null && c !== undefined && c !== false) e.appendChild(typeof c === "object" ? c : document.createTextNode(String(c)));
  return e;
}
const h = (tag, attrs, ...kids) => fill(document.createElement(tag), attrs, kids);
const sv = (tag, attrs, ...kids) => fill(document.createElementNS(NS, tag), attrs, kids);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// escaped text in which `x` is code and [text](https://...) is a link
const rich = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g, '<a href="$2">$1</a>');
const put = (id, s) => { $(id).innerHTML = rich(s); };
const fx = (x, d) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const sec = (x) => (x >= 99.95 ? x.toFixed(0) : x >= 9.995 ? x.toFixed(1) : x >= 0.005 ? x.toFixed(2) : "under 0.01");
const pct = (x) => (x >= 0.0995 ? Math.round(100 * x) + "%" : x >= 0.0005 ? (100 * x).toFixed(1) + "%" : "under 0.1%");
const count = (n, word) => n + " " + (n === 1 ? word : word.replace(/y$/, "ie") + "s");
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const CM1 = "cm⁻¹";
// seconds as text, in milliseconds below one second
const dur = (s) => (s >= 0.9995 ? s.toFixed(2) + " s" : s >= 0.00995 ? (1000 * s).toFixed(0) + " ms" : s >= 0.0000995 ? (1000 * s).toFixed(1) + " ms" : (1000 * s).toFixed(2) + " ms");
const freqText = (f, d) => (f < 0 ? Math.abs(f).toFixed(d) + "i" : f.toFixed(d));
const atomLabel = (i) => M.symbols[i] + (i + 1);
const list = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);

const tip = $("tip");
function showTip(ev, strong, rest) {
  tip.replaceChildren(h("b", { text: strong }), h("br"), h("span", { text: rest }));
  tip.hidden = false;
  const r = tip.getBoundingClientRect(), pad = 12;
  let x = ev.clientX + 14, y = ev.clientY - r.height - 12;
  if (x + r.width > innerWidth - pad) x = ev.clientX - r.width - 14;
  if (x < pad) x = pad;
  if (y < pad) y = ev.clientY + 18;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function tipAt(el, strong, rest) {
  const r = el.getBoundingClientRect();
  showTip({ clientX: r.left + r.width / 2, clientY: r.top }, strong, rest);
}
const hideTip = () => { tip.hidden = true; };
addEventListener("scroll", hideTip, { passive: true });

// ---------------------------------------------------------------- header
$("eyebrow").textContent = "axtb " + D.versions.axtb + " · tour";
$("title").textContent = cap(M.name) + " with " + D.model.label;
{
  const thr = (types) => Array.from(new Set(D.summary.steps.filter((s) => types.includes(s.calctype)).map((s) => s.threads))).sort((a, b) => a - b);
  const span = (a) => (a.length === 1 ? count(a[0], "thread") : a[0] + " to " + a[a.length - 1] + " threads");
  const sp = thr(["energy", "gradient"]), hs = thr(["hessian"]);
  put("lede", "`axtb_tour.py` ran " + count(D.tour.n_calculations, "calculation") + " on this machine" + (D.machine.cpu_model ? " (" + D.machine.cpu_model + ")" : "") +
    ". Together they take " + dur(D.tour.compute_s) + ", counting the fastest run of each: a calculation that takes under half a second was run three times. " +
    (D.tour.threads ? "A calculation could use at most " + count(D.tour.threads, "thread") + "; " : "axtb chose the threads among the " + D.machine.cpus_available + " CPUs it may use here; ") +
    "the energies and gradients ran on " + span(sp) + " and the Hessians on " + span(hs) + ". " +
    "Every number on this page comes from those runs. The data are embedded in this file and saved next to it as `axtb_tour.json`.");
}

const strongest = V.strongest;
function tile(label, value, unit, sub) {
  return h("div", { class: "tile" }, h("div", { class: "lab", text: label }),
    h("div", { class: "val" }, value, unit ? h("small", { text: " " + unit }) : null), h("div", { class: "sub", text: sub }));
}
const OR = D.orbitals, EV = (x) => fx(x, 2) + " eV";
const fmin = Math.min.apply(null, V.frequencies);
const isFF = MAIN.kind === "ff", WAT = MAIN.water;
{
  const t = dur(HS.wall_s).split(" ");
  $("tiles").append(
    tile("Energy", fx(HS.energy, 6), "Eh", M.formula + ", " + count(M.natoms, "atom") + (MAIN.nbf ? ", " + MAIN.nbf + " basis functions" : ", a force field")),
    tile("Vibrational analysis", t[0], t[1], "energy, gradient, " + (HS.method || "") + " Hessian, " + count(V.frequencies.length, "frequency") + (V.has_ir ? " and IR intensities" : "") + ", on " + count(HS.threads, "thread")),
    V.has_ir
      ? tile("Strongest IR band", Math.round(V.frequencies[strongest]), CM1, Math.round(V.ir_intensities[strongest]) + " km/mol; the lowest mode is at " + freqText(fmin, 0) + " " + CM1)
      : tile("Lowest mode", freqText(fmin, 0), CM1, "no IR intensities in this run"),
    OR && OR.gap_ev !== null ? tile("HOMO–LUMO gap", OR.gap_ev.toFixed(2), "eV", "HOMO " + EV(OR.ladder.find((l) => l.index === OR.homo).energy_ev) + ", LUMO " + EV(OR.ladder.find((l) => l.index === OR.lumo).energy_ev) + (OR.spin ? " (" + OR.spin + " spin)" : ""))
      : tile("HOMO–LUMO gap", isFF ? "None" : "No result", "", isFF ? "GFN-FF is a force field: it has no orbitals" : "the orbitals are missing"),
    WAT ? tile("In water", fx(WAT.delta_kcal_mol, 1), "kcal/mol", "relative to the gas phase, " + (WAT.correction ? "with GFN2-xTB’s ALPB solvation energy" : "ALPB implicit solvent"))
      : tile("In water", isFF ? "None" : "No result", "", isFF ? "axtb has no implicit solvent for GFN-FF" : "the step failed")
  );
}

function alertBox(text, bad) { const p = h("p", { class: "alert" + (bad ? " bad" : "") }); p.innerHTML = rich(text); $("alerts").append(p); }
{
  // one box for the methods at which this geometry is not a minimum
  const off = [];
  let anyImag = false, anySaddle = false;
  for (const m of MS) {
    const v = m.vibrations, g = m.hessian.max_gradient, big = g !== null && g > 1e-3;
    if (!(v.n_imaginary > 0 || big)) continue;
    anyImag = anyImag || v.n_imaginary > 0; anySaddle = anySaddle || (v.n_imaginary > 0 && !big);
    off.push(m.label + ": " + [big ? "largest gradient component " + g.toExponential(1) + " Eh/bohr" : "", v.n_imaginary > 0 ? count(v.n_imaginary, "imaginary frequency") : ""].filter(Boolean).join(", "));
  }
  if (off.length) {
    alertBox((off.length === MS.length && MS.length > 1 ? "This geometry is not a minimum of any of the methods. " : "This geometry is not a minimum of every method. ") + off.join("; ") +
      ". Harmonic frequencies are defined at a stationary point, where the gradient is zero, and a minimum has no imaginary ones" + (anyImag ? " (they are written with an i, and stored as negative numbers)" : "") +
      ", so read these frequencies with care." + (M.source === "file" && !D.tour.relaxed ? " `--relax` relaxes the structure with each method first." : "") +
      (D.tour.relaxed && anySaddle ? " A relaxation can end at a stationary point that is not a minimum when the starting structure is more symmetric than the minimum." : ""));
  }
  for (const m of MS) for (const w of m.hessian.warnings || []) alertBox("axtb warning (" + m.label + "): " + w);
  for (const l of D.summary.left_out || []) alertBox(l.method + " is left out, because it does not model this molecule. axtb said: " + l.reason);
  for (const f of D.failures || []) alertBox("The step “" + f.step + "” failed: " + f.error + " Problems can be reported at [the axtb issue tracker](" + K.issues + ").", true);
}

// ---------------------------------------------------------------- the molecule and its modes
const N = M.natoms, AX = M.display_axes, CEN = M.display_center;
const toView = (p, shift) => {
  const q = shift ? [p[0] - CEN[0], p[1] - CEN[1], p[2] - CEN[2]] : p;
  return [0, 1, 2].map((r) => AX[r][0] * q[0] + AX[r][1] * q[1] + AX[r][2] * q[2]);
};
const X0 = M.geometry_angstrom.map((p) => toView(p, true));      // the main method's structure: the frame of every drawing
// each method's own structure and modes in that frame (the tour superposed the structures)
const PM = MS.map((m) => {
  const v = m.vibrations, modes = v.normal_modes_cartesian.map((q) => q.map((d) => toView(d, false))), real = [];
  v.frequencies.forEach((f, i) => { if (f > 0) real.push(i); });
  return { m: m, v: v, ci: D.methods.indexOf(m), x0: m.geometry_angstrom.map((p) => toView(p, true)), modes: modes,
    mmax: modes.map((q) => Math.max.apply(null, q.map((d) => Math.hypot(d[0], d[1], d[2]))) || 1), fr: v.frequencies, it: v.ir_intensities, real: real };
});
const ELEMENTS = { H: ["#ffffff", .31], B: ["#ffb5b5", .84], C: ["#909090", .76], N: ["#3050f8", .71], O: ["#ff0d0d", .66], F: ["#90e050", .57],
  Si: ["#f0c8a0", 1.11], P: ["#ff8000", 1.07], S: ["#e6c62e", 1.05], Cl: ["#1ff01f", 1.02], Br: ["#a62929", 1.2], I: ["#940094", 1.39] };
const elem = (s) => ELEMENTS[s] || ["#d28ad2", 1.3];
const st = { k: MS.indexOf(MAIN), mode: strongest, playing: !reduceMotion, amp: 0.35, fwhm: 20 };
const cur = () => PM[st.k];
const mcolor = (p) => "var(--m" + Math.min(p.ci, 3) + ")";

function mix(hex, other, t) {
  const a = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)), b = [1, 3, 5].map((i) => parseInt(other.slice(i, i + 2), 16));
  return "rgb(" + a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",") + ")";
}

// The page's own drawing: an orthographic ball-and-stick projection in SVG, sorted by depth.
function SvgMol(host, opt) {
  const svg = sv("svg", { class: "mol", role: "img", "aria-label": "Ball-and-stick drawing of " + M.name });
  host.appendChild(svg);
  const ext = Math.max.apply(null, X0.map((p) => Math.hypot(p[0], p[1], p[2]))) + 1.25;
  svg.setAttribute("viewBox", [-ext, -ext * .88, 2 * ext, 2 * ext * .88].map((v) => v.toFixed(3)).join(" "));
  let defs = "<defs>";
  for (const s of new Set(M.symbols)) {
    const c = elem(s)[0], id = "lt-" + s;
    defs += '<radialGradient id="' + id + '" cx="34%" cy="30%" r="75%"><stop offset="0" stop-color="' + mix(c, "#ffffff", .62) +
      '"/><stop offset=".55" stop-color="' + c + '"/><stop offset="1" stop-color="' + mix(c, "#000000", .3) + '"/></radialGradient>';
  }
  defs += "</defs>";
  let R = [1, 0, 0, 0, 1, 0, 0, 0, 1], P = X0, arrows = null;
  const rot = (p) => [R[0] * p[0] + R[1] * p[1] + R[2] * p[2], R[3] * p[0] + R[4] * p[1] + R[5] * p[2], R[6] * p[0] + R[7] * p[1] + R[8] * p[2]];
  const f = (v) => v.toFixed(3);
  const radius = (i, z) => (.2 + .26 * Math.min(elem(M.symbols[i])[1], 1.3)) * (1 + .105 * z / ext);
  function draw() {
    const Q = P.map(rot), items = [];
    for (let i = 0; i < N; i++) items.push([Q[i][2], 0, i]);
    M.bonds.forEach((b, k) => items.push([(Q[b[0]][2] + Q[b[1]][2]) / 2, 1, k]));
    items.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    let s = defs;
    for (const it of items) {
      if (it[1]) {
        const ia = M.bonds[it[2]][0], ib = M.bonds[it[2]][1], a = Q[ia], b = Q[ib];
        const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1, ta = .85 * radius(ia, a[2]) / len, tb = .85 * radius(ib, b[2]) / len;
        if (ta + tb >= 1) continue;
        const xy = ' x1="' + f(a[0] + (b[0] - a[0]) * ta) + '" y1="' + f(-(a[1] + (b[1] - a[1]) * ta)) + '" x2="' + f(b[0] - (b[0] - a[0]) * tb) + '" y2="' + f(-(b[1] - (b[1] - a[1]) * tb)) + '"';
        s += '<line class="bo" stroke-width=".25"' + xy + '/><line class="bi" stroke-width=".15"' + xy + "/>";
      } else {
        const q = Q[it[2]], sym = M.symbols[it[2]], r = radius(it[2], q[2]);
        s += '<circle class="at" stroke-width=".03" cx="' + f(q[0]) + '" cy="' + f(-q[1]) + '" r="' + f(r) + '" fill="url(#lt-' + sym + ')"/>';
      }
    }
    for (const ar of arrows || []) {
      const a = rot(ar[0]), b = rot(ar[1]), dx = b[0] - a[0], dy = -(b[1] - a[1]), len = Math.hypot(dx, dy);
      if (len < .12) continue;
      const ux = dx / len, uy = dy / len, hx = b[0] - ux * .22, hy = -b[1] - uy * .22;
      s += '<line class="ar" stroke-width=".07" x1="' + f(a[0]) + '" y1="' + f(-a[1]) + '" x2="' + f(hx) + '" y2="' + f(hy) + '"/>' +
        '<polygon class="ar" stroke-width="0" points="' + [b[0], -b[1], hx - uy * .12, hy + ux * .12, hx + uy * .12, hy - ux * .12].map(f).join(" ") + '"/>';
    }
    svg.innerHTML = s;
  }
  function turn(ax, ay) {
    const cx = Math.cos(ax), sx = Math.sin(ax), cy = Math.cos(ay), sy = Math.sin(ay);
    const m = [cy, sx * sy, cx * sy, 0, cx, -sx, -sy, sx * cy, cx * cy], o = new Array(9);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = m[3 * r] * R[c] + m[3 * r + 1] * R[3 + c] + m[3 * r + 2] * R[6 + c];
    R = o;
  }
  let drag = null;
  const down = (e) => { drag = [e.clientX, e.clientY]; try { svg.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ } };
  const move = (e) => {
    if (!drag) return;
    turn((e.clientY - drag[1]) * .011, (e.clientX - drag[0]) * .011);
    drag = [e.clientX, e.clientY];
    draw();
  };
  const up = () => { drag = null; };
  svg.addEventListener("pointerdown", down); svg.addEventListener("pointermove", move);
  svg.addEventListener("pointerup", up); svg.addEventListener("pointercancel", up);
  if (opt.tilt) turn(opt.tilt * Math.PI / 180, 0);
  draw();
  return {
    gl: false,
    set(p, a) { P = p; arrows = a; draw(); },
    surfaces() {},
    theme() {},
    destroy() { svg.remove(); },
  };
}

// The same molecule with 3Dmol.js (WebGL), used when the script loads. The page turns the view
// itself, so that the wheel and vertical swipes keep scrolling the page.
function GlMol(host, opt) {
  const thin = !!opt.thin;
  const box = h("div", { class: "glbox" });
  host.appendChild(box);
  try {
    const viewer = window.$3Dmol.createViewer(box, { backgroundColor: css("--card"), antialias: true, nomouse: true });
    if (!viewer) throw new Error("no WebGL");
    const pad = (s, n) => (" ".repeat(n) + s).slice(-n);
    let mb = String(M.name).replace(/\s+/g, " ") + "\n  axtb_tour\n\n" + pad(String(N), 3) + pad(String(M.bonds.length), 3) + "  0  0  0  0  0  0  0  0999 V2000\n";
    X0.forEach((p, i) => { mb += pad(p[0].toFixed(4), 10) + pad(p[1].toFixed(4), 10) + pad(p[2].toFixed(4), 10) + " " + (M.symbols[i] + "   ").slice(0, 3) + " 0  0  0  0  0  0  0  0  0  0  0  0\n"; });
    M.bonds.forEach((b) => { mb += pad(String(b[0] + 1), 3) + pad(String(b[1] + 1), 3) + "  1  0  0  0  0\n"; });
    let model = N < 1000 ? viewer.addModel(mb + "M  END\n$$$$\n", "sdf") : null;
    if (!model || model.selectedAtoms({}).length !== N) {
      viewer.removeAllModels();
      model = viewer.addModel(N + "\n\n" + X0.map((p, i) => M.symbols[i] + " " + p.map((v) => v.toFixed(5)).join(" ")).join("\n") + "\n", "xyz");
    }
    const atoms = model.selectedAtoms({});
    if (atoms.length !== N) throw new Error("atom count");
    const STYLE = thin ? { stick: { radius: .09, colorscheme: "Jmol" }, sphere: { scale: .2, colorscheme: "Jmol" } }
      : { stick: { radius: .13, colorscheme: "Jmol" }, sphere: { scale: .27, colorscheme: "Jmol" } };
    model.setStyle({}, STYLE);
    viewer.zoomTo();
    if (opt.tilt) viewer.rotate(opt.tilt, "x");
    viewer.zoom(opt.zoom || .95); viewer.render();
    let drag = null;
    box.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; try { box.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ } });
    box.addEventListener("pointermove", (e) => {
      if (!drag) return;
      viewer.rotate((e.clientX - drag[0]) * .55, "vy"); viewer.rotate((e.clientY - drag[1]) * .55, "vx");
      drag = [e.clientX, e.clientY];
    });
    const up = () => { drag = null; };
    box.addEventListener("pointerup", up); box.addEventListener("pointercancel", up);
    box.addEventListener("wheel", (e) => { if (!e.ctrlKey) return; e.preventDefault(); viewer.zoom(e.deltaY < 0 ? 1.08 : 1 / 1.08); }, { passive: false });
    let arrowShapes = [], lobes = [];
    const drop = (shapes) => { for (const s of shapes) { try { viewer.removeShape(s); } catch (err) { /* already gone */ } } };
    return {
      gl: true,
      set(p, a) {
        for (let i = 0; i < N; i++) { atoms[i].x = p[i][0]; atoms[i].y = p[i][1]; atoms[i].z = p[i][2]; }
        model.setStyle({}, STYLE);
        if (arrowShapes.length) { drop(arrowShapes); arrowShapes = []; }
        if (a && a.length) {
          const col = css("--accent");
          arrowShapes = a.map((ar) => viewer.addArrow({ start: { x: ar[0][0], y: ar[0][1], z: ar[0][2] }, end: { x: ar[1][0], y: ar[1][1], z: ar[1][2] }, radius: .055, radiusRatio: 2.4, mid: .72, color: col }));
        }
        viewer.render();
      },
      // an orbital as two isosurfaces of a cube file's text: +iso and -iso
      surfaces(cube, iso) {
        drop(lobes); lobes = [];
        if (cube) {
          const vol = new window.$3Dmol.VolumeData(cube, "cube");
          lobes = [viewer.addIsosurface(vol, { isoval: iso, color: css("--orb-plus"), opacity: .84, smoothness: 3 }),
            viewer.addIsosurface(vol, { isoval: -iso, color: css("--orb-minus"), opacity: .84, smoothness: 3 })];
        }
        viewer.render();
      },
      theme() { viewer.setBackgroundColor(css("--card")); viewer.render(); },
      destroy() { box.remove(); },
    };
  } catch (err) {
    box.remove();
    throw err;
  }
}

// Every view starts as the page's own drawing and becomes a 3Dmol.js view when the script has loaded.
const VIEWS = [];
function addView(hostId, opt, refresh) {
  const v = { host: $(hostId), opt: opt, refresh: refresh, r: SvgMol($(hostId), opt) };
  VIEWS.push(v);
  return v;
}
function load3Dmol() {
  const s = document.createElement("script");
  s.src = "__3DMOL_SRC__"; s.integrity = "__3DMOL_SRI__"; s.crossOrigin = "anonymous"; s.referrerPolicy = "no-referrer";
  s.onload = () => {
    for (const v of VIEWS) {
      let state = "gl";
      try { const g = GlMol(v.host, v.opt); v.r.destroy(); v.r = g; } catch (err) { state = "nogl"; }
      v.refresh(state);
    }
  };
  s.onerror = () => { for (const v of VIEWS) v.refresh("offline"); };
  document.head.appendChild(s);
}
if (window.matchMedia) {
  const dark = window.matchMedia("(prefers-color-scheme: dark)"), again = () => { for (const v of VIEWS) v.r.theme(); };
  if (dark.addEventListener) dark.addEventListener("change", again); else if (dark.addListener) dark.addListener(again);
}
const WHY = {
  offline: "3Dmol.js could not be loaded (the page is offline, or the script was blocked)",
  nogl: "3Dmol.js could not start here (no WebGL)",
};

// ---------------------------------------------------------------- the vibrating molecule
function displaced(a) {
  const c = cur(), d = c.modes[st.mode], k = a / c.mmax[st.mode];
  return c.x0.map((p, i) => [p[0] + k * d[i][0], p[1] + k * d[i][1], p[2] + k * d[i][2]]);
}
function arrowsNow() {
  const c = cur(), d = c.modes[st.mode], k = (.8 + 1.4 * st.amp) / c.mmax[st.mode], out = [];
  for (let i = 0; i < N; i++) {
    if (Math.hypot(d[i][0], d[i][1], d[i][2]) < .14 * c.mmax[st.mode]) continue;
    out.push([c.x0[i], [c.x0[i][0] + k * d[i][0], c.x0[i][1] + k * d[i][1], c.x0[i][2] + k * d[i][2]]]);
  }
  return out;
}
let phase = 0, lastT = 0, onScreen = true;
const vibView = addView("viewer", {}, (state) => {
  $("viewer-note").textContent = (state === "gl" ? HOWTO + " Drawn with 3Dmol.js."
    : state === "own" ? "Drag to rotate." : "Drag to rotate. " + WHY[state] + ", so this is the page's own drawing.") + " The amplitude is exaggerated.";
  rest();
});
function rest() { vibView.r.set(cur().x0, st.playing ? null : arrowsNow()); }
function tick(ts) {
  requestAnimationFrame(tick);
  const dt = Math.min(.1, (ts - lastT) / 1000);
  lastT = ts;
  if (!st.playing || !onScreen) return;
  phase += dt * 2 * Math.PI / 1.25;
  vibView.r.set(displaced(st.amp * Math.sin(phase)), null);
}
if ("IntersectionObserver" in window) new IntersectionObserver((es) => { onScreen = es[0].isIntersecting; }).observe($("viewer"));

// ---------------------------------------------------------------- the spectra
// One curve per method, all on one scale; the lines, the marks on the axis and the clicks belong to the chosen method.
const anyIr = PM.some((p) => p.v.has_ir);
const KK = 100 / Math.LN10 / Math.PI;                         // epsilon = (100 / ln 10) A L(x), L a unit-area Lorentzian
function niceStep(x) { const p = Math.pow(10, Math.floor(Math.log10(x))), r = x / p; return (r <= 1 ? 1 : r <= 2 ? 2 : r <= 5 ? 5 : 10) * p; }
let spec = null;
function drawSpectrum() {
  const host = $("spectrum"), c = cur(), FR = c.fr, IT = c.it, REAL = c.real, hasIr = c.v.has_ir;
  const W = Math.max(280, Math.floor(host.clientWidth)), H = W < 520 ? 282 : 352;
  const m = { l: 52, r: 14, t: 46, b: 44 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  let top = 1000;
  for (const p of PM) for (const i of p.real) top = Math.max(top, p.fr[i]);
  const x1 = Math.max(1000, Math.ceil((top + 100) / 500) * 500);
  const X = (f) => m.l + (x1 - f) / x1 * pw;
  const g = st.fwhm / 2;
  const peak = (i) => (hasIr ? KK * IT[i] / g : 1);
  const xs = [], n = Math.max(240, pw * 2);
  for (let k = 0; k <= n; k++) xs.push(x1 * k / n);
  for (const p of PM) for (const i of p.real) xs.push(p.fr[i]);
  xs.sort((a, b) => a - b);
  const curve = (p) => xs.map((x) => { if (!p.v.has_ir) return 0; let y = 0; for (const i of p.real) { const d = x - p.fr[i]; y += KK * p.it[i] * g / (d * d + g * g); } return y; });
  const all = PM.map(curve), ys = all[st.k];
  let ymax = anyIr ? Math.max.apply(null, all.map((a) => Math.max.apply(null, a))) : 1;
  if (!(ymax > 0)) ymax = 1;
  const step = niceStep(ymax / 3.4), ytop = step * Math.ceil(ymax * 1.04 / step);
  const Y = (v) => m.t + ph - v / ytop * ph;
  const svg = sv("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
    "aria-label": "Infrared spectra of " + PM.map((p) => p.m.label).join(", ") + " between 0 and " + x1 + " wavenumbers; the chosen method, " + c.m.label + ", has " + count(REAL.length, "mode") + ". The table below the figure lists them." });
  for (let v = 0; v <= ytop + step / 2; v += step) {
    svg.append(sv("line", { class: v ? "grid" : "axis", x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }));
    if (anyIr) svg.append(sv("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end", text: Math.round(v).toLocaleString("en-US") }));
  }
  for (let f = 0; f <= x1; f += (pw < 380 ? 1000 : 500)) {
    svg.append(sv("line", { class: "axis", x1: X(f), x2: X(f), y1: m.t + ph, y2: m.t + ph + 5 }),
      sv("text", { x: X(f), y: m.t + ph + 19, "text-anchor": "middle", text: f }));
  }
  svg.append(sv("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", text: "wavenumber, " + CM1 }));
  if (anyIr) svg.append(sv("text", { x: 4, y: 12, text: "molar absorptivity, L mol⁻¹ cm⁻¹" }));
  const pathOf = (a) => { let dl = ""; xs.forEach((x, k) => { dl += (k ? "L" : "M") + X(x).toFixed(1) + " " + Y(a[k]).toFixed(1); }); return dl; };
  PM.forEach((p, k) => { if (k !== st.k && p.v.has_ir) svg.append(sv("path", { class: "curve off", style: "stroke:" + mcolor(p), d: pathOf(all[k]) })); });
  if (hasIr) {
    const dl = pathOf(ys);
    svg.append(sv("path", { class: "area", style: "fill:" + mcolor(c), d: dl + "L" + X(x1).toFixed(1) + " " + Y(0) + "L" + X(0).toFixed(1) + " " + Y(0) + "Z" }), sv("path", { class: "curve", style: "stroke:" + mcolor(c), d: dl }));
  }
  for (const i of REAL) {
    svg.append(sv("line", { class: "stick", style: "stroke:" + mcolor(c), x1: X(FR[i]), x2: X(FR[i]), y1: Y(0), y2: Y(Math.min(peak(i), ytop)) }),
      sv("line", { class: "stick", style: "stroke:" + mcolor(c), x1: X(FR[i]), x2: X(FR[i]), y1: Y(0) + 1, y2: Y(0) + 5 }));
  }
  // a few direct labels: the tallest separate peaks of the chosen method's curve
  const tops = [];
  const perPx = x1 / pw;
  for (let k = 1; k < xs.length - 1; k++) {
    if (!(ys[k] > ys[k - 1] && ys[k] >= ys[k + 1] && ys[k] > .07 * ymax)) continue;
    let alone = true;                                   // no higher point of the curve within 26 px
    for (let j = k - 1; j >= 0 && xs[k] - xs[j] < 26 * perPx && alone; j--) alone = ys[j] <= ys[k];
    for (let j = k + 1; j < xs.length && xs[j] - xs[k] < 26 * perPx && alone; j++) alone = ys[j] <= ys[k];
    if (alone) tops.push(k);
  }
  tops.sort((a, b) => ys[b] - ys[a]);
  const placed = [X(FR[st.mode] > 0 ? FR[st.mode] : -1e9)];
  for (const k of tops) {
    const px = X(xs[k]);
    if (placed.length > 6 || placed.some((q) => Math.abs(q - px) < 46) || px < m.l + 16 || px > W - m.r - 16) continue;
    placed.push(px);
    svg.append(sv("text", { x: px, y: Y(ys[k]) - 7, "text-anchor": "middle", text: Math.round(xs[k]) }));
  }
  const gSel = sv("g", { class: "sel" }), gHov = sv("g", { class: "hov" });
  const hit = sv("rect", { class: "hit", x: m.l, y: m.t - 20, width: pw, height: ph + 26 });
  svg.append(gSel, gHov, hit);
  spec = { W, H, m, X, Y, peak, ytop, gSel, gHov, svg };
  const pick = (ev) => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * (W / r.width);
    let near = -1, nd = 1e9, strong = -1, si = -1;
    for (const i of REAL) {
      const d = Math.abs(X(FR[i]) - px);
      if (d < nd) { nd = d; near = i; }
      if (d <= 7 && IT[i] > si) { si = IT[i]; strong = i; }
    }
    return strong >= 0 ? strong : near;
  };
  hit.addEventListener("pointermove", (ev) => {
    const i = pick(ev);
    if (i < 0) return;
    gHov.replaceChildren(sv("line", { x1: X(FR[i]), x2: X(FR[i]), y1: Y(0), y2: m.t }), sv("circle", { cx: X(FR[i]), cy: Y(Math.min(peak(i), ytop)), r: 4 }));
    showTip(ev, FR[i].toFixed(1) + " " + CM1, c.m.label + " · " + (hasIr ? IT[i].toFixed(1) + " km/mol · " : "") + "mode " + (i + 1) + " · click to show it");
  });
  hit.addEventListener("pointerleave", () => { gHov.replaceChildren(); hideTip(); });
  hit.addEventListener("click", (ev) => { const i = pick(ev); if (i >= 0) select(i); });
  host.replaceChildren(svg);
  markSelection();
}
function markSelection() {
  if (!spec) return;
  const i = st.mode, s = spec, FR = cur().fr;
  s.gSel.replaceChildren();
  if (!(FR[i] > 0)) return;
  const x = s.X(FR[i]), label = FR[i].toFixed(0) + " " + CM1, w = label.length * 7 + 10;
  const lx = Math.min(Math.max(x, s.m.l + w / 2), s.W - s.m.r - w / 2);
  s.gSel.append(sv("line", { x1: x, x2: x, y1: s.Y(0), y2: s.m.t - 4 }),
    sv("rect", { x: lx - w / 2, y: s.m.t - 21, width: w, height: 16, rx: 4 }),
    sv("text", { x: lx, y: s.m.t - 9, "text-anchor": "middle", text: label }),
    sv("circle", { cx: x, cy: s.Y(Math.min(s.peak(i), s.ytop)), r: 5 }));
}
$("spectrum").addEventListener("keydown", (ev) => {
  const k = ev.key, n = cur().fr.length;
  if (k === "ArrowLeft" || k === "ArrowUp") { select(Math.min(n - 1, st.mode + 1)); ev.preventDefault(); }
  if (k === "ArrowRight" || k === "ArrowDown") { select(Math.max(0, st.mode - 1)); ev.preventDefault(); }
});
$("spectrum").setAttribute("aria-label", "Infrared spectra. The arrow keys move through the modes of the chosen method.");

// ---------------------------------------------------------------- choosing a method and a mode
const sel = $("mode-select");
function fillModes() {
  const c = cur(), FR = c.fr, IT = c.it, hasIr = c.v.has_ir, nModes = FR.length;
  sel.replaceChildren();
  FR.forEach((f, i) => sel.append(h("option", { value: i, text: (i + 1) + ": " + freqText(f, 1) + " " + CM1 + (hasIr ? " (" + IT[i].toFixed(IT[i] < 10 ? 1 : 0) + " km/mol)" : "") })));
  $("modes-summary").textContent = "All " + count(nModes, "mode") + " of " + c.m.label + " as a table";
  const tb = h("tbody");
  FR.forEach((f, i) => {
    const nt = c.v.mode_notes[i] || { atoms: [] };
    tb.append(h("tr", { id: "mode-row-" + i },
      h("td", null, h("button", { type: "button", text: String(i + 1), "aria-label": "Show mode " + (i + 1), onclick: () => { select(i); $("viewer").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" }); } })),
      h("td", { class: "n", text: freqText(f, 1) }), h("td", { class: "n", text: hasIr ? IT[i].toFixed(2) : "" }),
      h("td", { class: "n", text: c.v.reduced_masses ? c.v.reduced_masses[i].toFixed(3) : "" }),
      h("td", { text: nt.atoms.map(atomLabel).join(", ") + (nt.bond ? "; " + atomLabel(nt.bond[0]) + "–" + atomLabel(nt.bond[1]) + " distance" : "") })));
  });
  $("mode-table").replaceChildren(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Mode" }), h("th", { class: "n", text: "Wavenumber, " + CM1 }),
    h("th", { class: "n", text: "IR intensity, km/mol" }), h("th", { class: "n", text: "Reduced mass, u" }), h("th", { text: "Moves most" }))), tb));
}
function select(i) {
  const c = cur(), FR = c.fr, IT = c.it;
  st.mode = i; phase = 0;
  sel.value = String(i);
  const mn = c.v.mode_notes[i] || { atoms: [] };
  let text = c.m.label + ", mode " + (i + 1) + " of " + FR.length + ": " + freqText(FR[i], 1) + " " + CM1;
  if (c.v.has_ir) text += ", IR intensity " + IT[i].toFixed(1) + " km/mol";
  if (c.v.reduced_masses) text += ", reduced mass " + c.v.reduced_masses[i].toFixed(2) + " u";
  text += ". ";
  if (mn.atoms.length) text += (mn.atoms.length === 1 ? "The atom that moves most is " : "The atoms that move most are ") + list(mn.atoms.map(atomLabel)) + ". ";
  if (mn.bond) text += "The " + atomLabel(mn.bond[0]) + "–" + atomLabel(mn.bond[1]) + " distance changes most.";
  $("mode-caption").textContent = text;
  document.querySelectorAll("#mode-table tr.on").forEach((r) => r.classList.remove("on"));
  const row = $("mode-row-" + i);
  if (row) row.classList.add("on");
  drawSpectrum();
  rest();
}
function setMethod(k) {
  st.k = k;
  document.querySelectorAll("#method-buttons button").forEach((b, j) => b.setAttribute("aria-pressed", String(j === k)));
  fillModes();
  select(cur().v.strongest);
}
PM.forEach((p, k) => $("method-buttons").append(h("button", { type: "button", "aria-pressed": "false", onclick: () => setMethod(k) }, h("span", { class: "sw m" + Math.min(p.ci, 3) }), p.m.label)));
$("pick-label").textContent = PM.length > 1 ? "Method:" : "";
$("prev").addEventListener("click", () => select(Math.max(0, st.mode - 1)));
$("next").addEventListener("click", () => select(Math.min(cur().fr.length - 1, st.mode + 1)));
sel.addEventListener("change", () => select(+sel.value));
const playBtn = $("play");
const setPlay = (p) => { st.playing = p; playBtn.textContent = p ? "Pause" : "Play"; playBtn.setAttribute("aria-pressed", String(p)); rest(); };
playBtn.addEventListener("click", () => setPlay(!st.playing));
$("amp").addEventListener("input", (e) => { st.amp = +e.target.value; if (!st.playing) rest(); });
$("fwhm").addEventListener("input", (e) => { st.fwhm = +e.target.value; $("fwhm-out").textContent = st.fwhm + " " + CM1; drawSpectrum(); });
$("fwhm-out").textContent = st.fwhm + " " + CM1;

const WHERE = D.tour.relaxed ? "Each method is at the structure that qcopt relaxed with it, starting from the file."
  : M.source === "file" ? "All methods use the one geometry of the file."
  : "Each method is at its own minimum of " + M.name + "; the " + (PM.length === 3 ? "three" : PM.length) + " structures are in the tour script.";
put("vib-intro", "One call to `axtb.compute` per method returned the energy, the gradient, the analytic Hessian and, from it, the harmonic frequencies" +
  (anyIr ? " with their IR intensities" : "") + " and the thermochemistry. " + WHERE +
  " Choose a method, then click a peak of its spectrum, or use the arrows, to see the atoms move in that normal mode.");
$("spec-title").textContent = anyIr ? "Infrared spectra of " + M.name : "Vibrational frequencies of " + M.name;
{
  const weak = PM.filter((p) => p.v.has_ir && p.v.ir_intensities[p.v.strongest] < .15 * Math.max.apply(null, PM.map((q) => (q.v.has_ir ? q.v.ir_intensities[q.v.strongest] : 0))));
  put("spec-caption", anyIr
    ? "One curve per method, all on one scale. The thick curve and the thin vertical lines belong to the chosen method: each line is one normal mode, and the marks under the axis show where all of them are. " +
      "A curve is the sum of its modes, each broadened by a Lorentzian of the chosen full width at half maximum. The frequencies are harmonic and not scaled." +
      weak.map((p) => " " + p.m.label + "’s bands are low on this scale: its strongest has " + p.v.ir_intensities[p.v.strongest].toFixed(0) + " km/mol.").join("")
    : "Each line is one normal mode of the chosen method. These runs have no IR intensities, so all lines have the same height.");
}
{
  const rows = [];
  const add = (what, value, where) => { if (value !== null && value !== undefined) rows.push([what, value, where]); };
  add("Zero-point energy", V.zero_point_energy === null ? null : V.zero_point_energy.toFixed(6) + " Eh", "out.results.thermochemistry[0].zero_point_energy");
  add("Gibbs energy at " + V.temperature + " K", V.gibbs_energy === null ? null : fx(V.gibbs_energy, 6) + " Eh", "out.results.thermochemistry[0].total.gibbs");
  add("Dipole moment", MAIN.dipole_debye === null ? null : MAIN.dipole_debye.toFixed(2) + " D", "out.results.dipole_moment (e·bohr)");
  add("Point group", V.point_group, "vib.point_group");
  add("Largest gradient component", HS.max_gradient === null ? null : HS.max_gradient.toExponential(1) + " Eh/bohr", "out.results.gradient");
  add("How the Hessian was made", HS.method, "out.record[\"hessian\"][\"method\"]");
  add("Conventions", D.conventions, "out.resolved.settings[\"conventions\"]");
  add("Numerics identity", D.versions.numerics, "out.record[\"numerics\"]");
  const tb = h("tbody");
  for (const r of rows) tb.append(h("tr", null, h("td", { text: r[0] }), h("td", { class: "n", text: String(r[1]) }), h("td", null, h("code", { text: r[2] }))));
  $("also").append(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Quantity" }), h("th", { class: "n", text: "Value" }), h("th", { text: "Where it is" }))), tb));
  put("also-intro", "The " + D.model.label + " result holds more than the page draws. `out` and `vib` are the names used in the code further down.");
}

// ---------------------------------------------------------------- the methods side by side
{
  const WORD = { 1: "One method", 2: "Two methods", 3: "Three methods", 4: "Four methods" };
  $("methods-title").textContent = (WORD[PM.length] || PM.length + " methods") + ", one molecule";
  const scf = PM.filter((p) => p.m.kind === "scf"), ff = PM.filter((p) => p.m.kind === "ff");
  put("methods-intro", (ff.length ? list(ff.map((p) => p.m.label)) + " is a force field: its energy is a sum of terms for bonds, angles, torsions, atomic charges and dispersion, and it has no orbitals. " : "") +
    (scf.length ? list(scf.map((p) => p.m.label)) + (scf.length === 1 ? " is a semiempirical tight-binding method" : " are semiempirical tight-binding methods") +
      ": a self-consistent electronic structure of the valence electrons in a small basis set" + (scf[0].m.nbf ? " (" + scf[0].m.nbf + " functions here)" : "") + ". " : "") +
    "They differ in cost by orders of magnitude, so the figure has a logarithmic axis.");
  // wall times on a logarithmic axis: one row per method
  const drawTimes = () => {
    const host = $("times"), W = Math.max(280, Math.floor(host.clientWidth)), narrow = W < 520;
    const m = { l: narrow ? 12 : 118, r: 16, t: narrow ? 8 : 12, b: 40 }, rowH = narrow ? 58 : 46, H = m.t + rowH * PM.length + m.b, pw = W - m.l - m.r;
    const ts = []; PM.forEach((p) => ts.push(p.m.single_point.wall_s, p.m.hessian.wall_s));
    const lo = Math.log10(Math.min.apply(null, ts)) - .75, hi = Math.log10(Math.max.apply(null, ts)) + .6;
    const X = (t) => m.l + (Math.log10(t) - lo) / (hi - lo) * pw;
    const svg = sv("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": "Wall times on a logarithmic axis: " + PM.map((p) => p.m.label + ": energy and gradient " + dur(p.m.single_point.wall_s) + ", Hessian " + dur(p.m.hessian.wall_s)).join("; ") });
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) {
      const t = Math.pow(10, e), x = X(t);
      svg.append(sv("line", { class: "grid", x1: x, x2: x, y1: m.t, y2: H - m.b + 4 }), sv("text", { x: x, y: H - m.b + 19, "text-anchor": "middle", text: dur(t).replace(".0 ms", " ms").replace(".00 s", " s") }));
    }
    svg.append(sv("text", { x: m.l + pw / 2, y: H - 5, "text-anchor": "middle", text: "wall time of one call (logarithmic axis)" }));
    PM.forEach((p, k) => {
      const y = m.t + rowH * k + (narrow ? 38 : rowH / 2), a = X(p.m.single_point.wall_s), b = X(p.m.hessian.wall_s), col = mcolor(p);
      svg.append(sv("text", { class: "name", x: narrow ? m.l : m.l - 12, y: narrow ? y - 20 : y + 4, "text-anchor": narrow ? "start" : "end", text: p.m.label }),
        sv("line", { class: "link", style: "stroke:" + col, x1: a, x2: b, y1: y, y2: y }),
        sv("circle", { cx: a, cy: y, r: 6, style: "fill:var(--card);stroke:" + col, "stroke-width": 2.5 }),
        sv("circle", { cx: b, cy: y, r: 7, style: "fill:" + col }),
        sv("text", { class: "val", x: a - 11, y: y + 4, "text-anchor": "end", text: dur(p.m.single_point.wall_s) }),
        sv("text", { class: "val", x: b + 12, y: y + 4, "text-anchor": "start", text: dur(p.m.hessian.wall_s) }));
    });
    host.replaceChildren(svg);
  };
  drawTimes();
  let tw = $("times").clientWidth;
  const again = () => { const w = $("times").clientWidth; if (w !== tw) { tw = w; drawTimes(); } };
  if ("ResizeObserver" in window) new ResizeObserver(again).observe($("times")); else addEventListener("resize", again);
  $("times-title").textContent = "Wall time of one call to axtb.compute, by method";
  const repeated = D.summary.steps.every((s) => s.runs > 1);
  put("times-caption", "Open circle: energy and gradient. Filled circle: the Hessian with its vibrational analysis" + (scf.length ? " (for an SCF method it includes the reference SCF)" : "") + ". " +
    "Each step of the axis is a factor of ten. " + (repeated ? "Each time is the fastest of three runs." : "A time under half a second is the fastest of three runs; longer calculations ran once.") +
    " Each call starts from nothing: no set-up or wavefunction is reused from the call before.");
  // the numbers: one column per method
  const anyRmsd = PM.some((p) => p.m.rmsd_to_main_angstrom > 1e-4), anyWater = PM.some((p) => p.m.water), anyGap = PM.some((p) => typeof p.m.gap_ev === "number");
  const rows = [
    ["Kind of method", (p) => (p.m.kind === "ff" ? "force field" : "tight binding, " + p.m.nbf + " basis functions")],
    ["Energy and gradient", (p) => dur(p.m.single_point.wall_s) + " · " + count(p.m.single_point.threads, "thread")],
    scf.length ? ["SCF iterations of that call", (p) => (p.m.single_point.scf_iterations ? String(p.m.single_point.scf_iterations) : "none")] : null,
    ["Hessian and vibrational analysis", (p) => dur(p.m.hessian.wall_s) + " · " + count(p.m.hessian.threads, "thread")],
    ["Normal modes, " + CM1, (p) => freqText(Math.min.apply(null, p.fr), 0) + " to " + freqText(Math.max.apply(null, p.fr), 0)],
    ["Imaginary modes", (p) => String(p.v.n_imaginary)],
    ["Strongest IR band", (p) => (p.v.has_ir ? Math.round(p.fr[p.v.strongest]) + " " + CM1 + " · " + Math.round(p.v.ir_intensities[p.v.strongest]) + " km/mol" : "no intensities")],
    ["Zero-point energy", (p) => (p.v.zero_point_energy === null ? "" : (p.v.zero_point_energy * 627.5094740628974).toFixed(1) + " kcal/mol")],
    anyGap ? ["HOMO–LUMO gap", (p) => (typeof p.m.gap_ev === "number" ? p.m.gap_ev.toFixed(2) + " eV" : "no orbitals")] : null,
    ["Dipole moment", (p) => (typeof p.m.dipole_debye === "number" ? p.m.dipole_debye.toFixed(2) + " D" : "")],
    anyWater ? ["In water, relative to the gas phase", (p) => (p.m.water ? fx(p.m.water.delta_kcal_mol, 1) + " kcal/mol" : "no solvent model")] : null,
    ["Largest gradient component", (p) => (p.m.hessian.max_gradient === null ? "" : p.m.hessian.max_gradient.toExponential(1) + " Eh/bohr")],
    anyRmsd ? ["Distance to the " + D.model.label + " structure (RMSD)", (p) => (p.m === MAIN ? "" : p.m.rmsd_to_main_angstrom.toFixed(2) + " Å" + (typeof p.m.rmsd_heavy_to_main_angstrom === "number" && M.symbols.includes("H") ? " · " + p.m.rmsd_heavy_to_main_angstrom.toFixed(2) + " Å without H" : ""))] : null,
  ].filter(Boolean);
  const hr = h("tr", null, h("th"));
  for (const p of PM) hr.append(h("th", { class: "n" + (p.m === MAIN ? " main" : "") }, h("span", { class: "sw m" + Math.min(p.ci, 3) }), p.m.label));
  const tb = h("tbody");
  for (const r of rows) {
    const tr = h("tr", null, h("td", { text: r[0] }));
    for (const p of PM) tr.append(h("td", { class: "n" + (p.m === MAIN ? " main" : ""), text: r[1](p) }));
    tb.append(tr);
  }
  $("compare").append(h("table", null, h("thead", null, hr), tb));
  put("compare-note", (PM.length > 1 ? "The highlighted column is the main method of this page. " : "") + WHERE + " Total energies of different methods have different zeros and cannot be compared with each other, so the table has none." +
    (anyRmsd ? " RMSD: root-mean-square distance of the atoms after the best superposition of all atoms; the second number leaves the hydrogen atoms out of the sum." : ""));
}

// ---------------------------------------------------------------- the orbitals
if (OR) {
  const G = OR.grid, shown = OR.shown, BOHR = 0.529177;        // 3Dmol.js reads cube files in bohr with this factor
  const ost = { k: Math.max(0, shown.findIndex((o) => o.index === OR.homo)), share: 75, state: "own" };
  const nel = (o) => Math.round(o.occupation);
  const electrons = (o) => (nel(o) > 0 ? "occupied by " + count(nel(o), "electron") : "empty");
  // the values on the grid (one signed byte per point: sign(v) sqrt(|v| / top) 127), the cube file 3Dmol.js reads, and the sorted densities
  function prepare(o) {
    if (o.vals) return;
    const raw = atob(o.values_b64_int8_sqrt), n = raw.length, vals = new Float32Array(n), dens = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let q = raw.charCodeAt(i);
      if (q & 0x80) q -= 0x100;
      const a = q / 127;
      vals[i] = (q < 0 ? -1 : 1) * a * a * o.top; dens[i] = vals[i] * vals[i];
    }
    dens.sort();
    let total = 0;
    for (let i = 0; i < n; i++) total += dens[i];
    o.vals = vals; o.dens = dens; o.total = total;
    const f6 = (x) => x.toFixed(6), lines = ["axtb tour: " + o.name, "orbital values on a grid, bohr",
      N + " " + G.origin_bohr.map(f6).join(" "), G.n[0] + " " + f6(G.spacing_bohr) + " 0 0", G.n[1] + " 0 " + f6(G.spacing_bohr) + " 0", G.n[2] + " 0 0 " + f6(G.spacing_bohr)];
    X0.forEach((q) => lines.push("6 0 " + q.map((x) => f6(x / BOHR)).join(" ")));
    const row = G.n[2], parts = new Array(Math.ceil(n / row));
    for (let r = 0; r < parts.length; r++) { let t = ""; for (let i = r * row; i < Math.min(n, (r + 1) * row); i++) t += vals[i].toExponential(3) + " "; parts[r] = t; }
    o.cube = lines.join("\n") + "\n" + parts.join("\n") + "\n";
  }
  // |psi| on the surface that encloses `share` percent of the orbital's density on the grid
  function isoFor(o, share) {
    const want = share / 100 * o.total;
    let acc = 0;
    for (let i = o.dens.length - 1; i >= 0; i--) { acc += o.dens[i]; if (acc >= want) return Math.sqrt(o.dens[i]); }
    return Math.sqrt(o.dens[0]);
  }
  const orbView = addView("orb-viewer", { thin: true, tilt: -58, zoom: 1.3 }, (state) => { ost.state = state; showOrbital(); });
  function showOrbital() {
    const o = shown[ost.k];
    document.querySelectorAll("#orb-buttons button").forEach((b, k) => b.setAttribute("aria-pressed", String(k === ost.k)));
    let text = o.name + ": orbital " + (o.index + 1) + " of " + OR.n_orbitals + (OR.spin ? " (" + OR.spin + " spin)" : "") + ", " + EV(o.energy_ev) + ", " + electrons(o) + ". ";
    if (orbView.r.gl && o.values_b64_int8_sqrt) {
      prepare(o);
      orbView.r.surfaces(o.cube, isoFor(o, ost.share));
      text += "The surface encloses " + ost.share + "% of the orbital’s density. Blue is where the wave function is positive, red where it is negative.";
      if (Math.abs(o.norm_on_grid - 1) > .05) text += " On this grid the density sums to " + o.norm_on_grid.toFixed(2) + ", not 1: the box or the grid is too coarse for this orbital, and the surface may be cut off.";
      $("orb-note").textContent = HOWTO + " Drawn with 3Dmol.js.";
    } else {
      $("orb-note").textContent = !o.values_b64_int8_sqrt ? "This page was written without the orbital values on the grid, so the surfaces are not drawn."
        : ost.state === "own" ? "The surfaces appear when 3Dmol.js has loaded."
        : "The orbital surfaces need 3Dmol.js: " + WHY[ost.state] + ". The energies and the ladder do not need it.";
    }
    $("orb-caption").textContent = text;
    drawLadder();
  }
  shown.forEach((o, k) => $("orb-buttons").append(h("button", { type: "button", text: o.name, "aria-pressed": "false", onclick: () => { ost.k = k; showOrbital(); } })));
  $("orb-share").addEventListener("change", (e) => { ost.share = +e.target.value; showOrbital(); });
  $("orb-share").addEventListener("input", (e) => { $("orb-share-out").textContent = e.target.value + "%"; });
  $("orb-share-out").textContent = ost.share + "%";

  function drawLadder() {
    const host = $("ladder"), W = Math.max(250, Math.floor(host.clientWidth)), H = 360, m = { l: 46, r: 8, t: 14, b: 14 };
    const L = OR.ladder, es = L.map((l) => l.energy_ev), lo = Math.min.apply(null, es), hi = Math.max.apply(null, es), span = (hi - lo) || 1;
    const Y = (e) => m.t + (hi - e) / span * (H - m.t - m.b);
    const x0 = m.l + 14, x1 = x0 + Math.min(92, (W - m.l) * .3), xl = x1 + 26;
    const svg = sv("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": "Orbital energies near the gap, in eV: " + L.map((l) => l.name + " " + l.energy_ev.toFixed(2)).join(", ") });
    svg.append(sv("line", { class: "axis", x1: m.l, x2: m.l, y1: m.t - 6, y2: H - m.b + 6 }));
    const step = niceStep(span / 5);
    for (let e = Math.ceil(lo / step) * step; e <= hi + 1e-9; e += step) {
      svg.append(sv("line", { class: "axis", x1: m.l - 4, x2: m.l, y1: Y(e), y2: Y(e) }), sv("text", { x: m.l - 8, y: Y(e) + 4, "text-anchor": "end", text: fx(e, step < 1 ? 1 : 0) }));
    }
    // labels to the right of the levels, moved apart where levels are close
    const order = L.map((l, i) => i).sort((a, b) => Y(es[a]) - Y(es[b])), ly = {};
    let prev = -1e9;
    for (const i of order) { ly[i] = Math.max(Y(es[i]), prev + 16); prev = ly[i]; }
    let over = prev - (H - 4);
    if (over > 0) for (let k = order.length - 1; k >= 0 && over > 0; k--) { const i = order[k], room = k ? ly[i] - ly[order[k - 1]] - 16 : ly[i] - 10; ly[i] -= over; over -= Math.max(0, Math.min(room, over)); }
    if (OR.gap_ev !== null) {
      const ya = Y(es[L.findIndex((l) => l.index === OR.lumo)]) + 5, yb = Y(es[L.findIndex((l) => l.index === OR.homo)]) - 5, xm = (x0 + x1) / 2;
      if (yb - ya > 26) {
        svg.append(sv("line", { class: "gap", x1: xm, x2: xm, y1: ya, y2: (ya + yb) / 2 - 10 }), sv("line", { class: "gap", x1: xm, x2: xm, y1: (ya + yb) / 2 + 8, y2: yb }),
          sv("path", { class: "gap", fill: "none", d: "M" + (xm - 3.5) + " " + (ya + 5) + "L" + xm + " " + ya + "L" + (xm + 3.5) + " " + (ya + 5) + "M" + (xm - 3.5) + " " + (yb - 5) + "L" + xm + " " + yb + "L" + (xm + 3.5) + " " + (yb - 5) }),
          sv("text", { class: "gaptext", x: xm, y: (ya + yb) / 2 + 4, "text-anchor": "middle", text: OR.gap_ev.toFixed(2) + " eV" }));
      }
    }
    L.forEach((l, i) => {
      const k = shown.findIndex((o) => o.index === l.index), y = Y(l.energy_ev);
      const g = sv("g", { class: (k >= 0 ? "can" : "") + (k === ost.k ? " on" : "") });
      g.append(sv("line", { class: "lvl" + (nel(l) > 0 ? "" : " empty"), x1: x0, x2: x1, y1: y, y2: y }));
      const ne = nel(l);
      for (let j = 0; j < ne; j++) g.append(sv("circle", { class: "el", cx: (x0 + x1) / 2 + (j - (ne - 1) / 2) * 11, cy: y, r: 3.6 }));
      g.append(sv("path", { class: "lead", fill: "none", d: "M" + (x1 + 5) + " " + y + "L" + (xl - 14) + " " + ly[i] + "L" + (xl - 4) + " " + ly[i] }),
        sv("text", { class: "name", x: xl, y: ly[i] + 4, text: l.name }), sv("text", { class: "name", x: W - m.r, y: ly[i] + 4, "text-anchor": "end", text: fx(l.energy_ev, 2) }));
      const hit = sv("rect", { class: "hit", x: x0 - 8, y: Math.min(y, ly[i]) - 8, width: W - x0, height: Math.abs(ly[i] - y) + 16, tabindex: k >= 0 ? "0" : null,
        role: k >= 0 ? "button" : null, "aria-label": k >= 0 ? "Show " + l.name : null });
      const say = (ev) => showTip(ev, EV(l.energy_ev), l.name + " · " + electrons(l) + (k >= 0 ? " · click to draw it" : " · not among the orbitals the page can draw"));
      hit.addEventListener("pointermove", say); hit.addEventListener("pointerleave", hideTip);
      if (k >= 0) {
        hit.addEventListener("click", () => { ost.k = k; showOrbital(); });
        hit.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); ost.k = k; showOrbital(); } });
      }
      g.append(hit);
      svg.append(g);
    });
    host.replaceChildren(svg);
  }
  put("orb-intro", "The " + D.model.label + " call also returned the molecular orbitals: their energies and occupations and, because the keywords asked for them with `\"output\": {\"orbitals\": True}`, " +
    "their coefficients, with the basis set. The tour evaluated the " + count(shown.length, "orbital") + " around the HOMO–LUMO gap on a grid of " + G.n.join(" × ") +
    " points to draw them. Pick one below or on the energy ladder.");
  $("ladder-title").textContent = "Orbital energies near the gap, in eV" + (OR.spin ? " (" + OR.spin + " spin)" : "");
  const ck = OR.checks;
  put("ladder-caption", "Orbital energies of the tight-binding Hamiltonian, to scale; each dot is an electron." + (OR.gap_ev !== null ? " The HOMO–LUMO gap is " + OR.gap_ev.toFixed(2) + " eV." : "") +
    " The basis set holds valence orbitals only" + (MAIN.nbf ? " (" + MAIN.nbf + " functions)" : "") + ", so there are few empty levels. In the result, the energies are `out.results.wavefunction.orbitals.energies_a`, in Eh. " +
    "As a check of the drawing: on the grid, the density of each drawn orbital sums to between " +
    Math.min.apply(null, ck.norms_on_grid).toFixed(3) + " and " + Math.max.apply(null, ck.norms_on_grid).toFixed(3) + " (exactly 1 in the limit of a fine grid)" +
    (ck.homo_lumo_overlap_on_grid !== null ? ", and the overlap of HOMO and LUMO is " + fx(ck.homo_lumo_overlap_on_grid, 4) + " (exactly 0)" : "") + ".");
  orbView.refresh("own");
  let lw = $("ladder").clientWidth;
  const again = () => { const w = $("ladder").clientWidth; if (w !== lw) { lw = w; drawLadder(); } };
  if ("ResizeObserver" in window) new ResizeObserver(again).observe($("ladder")); else addEventListener("resize", again);
} else {
  put("orb-intro", isFF ? "GFN-FF is a force field: it has no orbitals. Run the tour with `--method gfn2` or `--method gxtb-v2.0.1` to see them."
    : "The orbitals are missing from this run (see the message at the top of the page).");
  $("orb-split").remove();
}

// ---------------------------------------------------------------- where the time went
{
  const KIND = {}; D.kinds.forEach((k) => { KIND[k.id] = k; });
  const calls = [];                                   // one bar per call: each method's Hessian call, then its energy and gradient
  for (const p of PM) calls.push({ p: p, what: "Hessian", t: p.m.hessian.timings, wall: p.m.hessian.wall_s }, { p: p, what: "energy and gradient", t: p.m.single_point.timings, wall: p.m.single_point.wall_s });
  const used = D.kinds.filter((k) => calls.some((c) => c.t.kinds[k.id] > 0));
  const nKeys = PM.reduce((a, p) => a + p.m.hessian.timings.n_keys, 0);
  put("time-intro", "With every result axtb returns the seconds of named phases, in `out.execution.timings`: " + nKeys + " numbers for the " + count(PM.length, "Hessian call") +
    " of this page. Here they are grouped by kind of work. Each bar is one call, drawn at full width whatever it took; the time of the call is at its right. " +
    "A Hessian call also returns the energy and gradient, which is why its bar has their kinds of work too. Time that no named phase covers is shown as not attributed.");
  $("time-title").textContent = "Each call by kind of work";
  const keyText = (rows) => rows.slice(0, 4).map((r) => r.key + " " + dur(r.seconds)).join(", ") + (rows.length > 4 ? ", and " + (rows.length - 4) + " more" : "");
  const segment = (cls, seconds, label, strong, rest) => {
    const seg = h("div", { class: "seg " + cls, style: "flex:" + (1e6 * seconds).toFixed(1) + " 1 0", tabindex: "0" }, label);
    const say = (ev, at) => (at ? tipAt : showTip)(ev, strong, rest);
    seg.addEventListener("pointermove", (ev) => say(ev, false)); seg.addEventListener("pointerleave", hideTip);
    seg.addEventListener("focus", () => say(seg, true)); seg.addEventListener("blur", hideTip);
    return seg;
  };
  const bars = [];
  for (const c of calls) {
    const total = D.kinds.reduce((a, k) => a + (c.t.kinds[k.id] || 0), 0) || 1;
    const bar = h("div", { class: "tbar", role: "img", "aria-label": c.p.m.label + ", " + c.what + ", " + dur(c.t.total) + ": " +
      used.filter((k) => c.t.kinds[k.id] > 0).map((k) => k.label + " " + dur(c.t.kinds[k.id])).join("; ") });
    for (const k of D.kinds) {
      const v = c.t.kinds[k.id];
      if (!(v > 0)) continue;
      const rows = c.t.rows.filter((r) => r.kind === k.id).sort((a, b) => b.seconds - a.seconds), share = v / total, lab = share >= .08;
      bar.append(segment("k-" + k.id + (lab ? " lab" : ""), v, lab ? h("span", { text: pct(share) }) : null, dur(v) + " · " + pct(share),
        c.p.m.label + ", " + c.what + " · " + k.label + (rows.length ? ": " + keyText(rows) : "")));
    }
    bars.push(bar);
    $("stagebars").append(h("div", { class: "stage" }, h("div", { class: "name" }, h("span", { class: "sw m" + Math.min(c.p.ci, 3) }), c.p.m.label, h("small", { text: " · " + c.what })),
      h("div", null, bar), h("div", { class: "s", text: dur(c.wall) })));
  }
  // a label that does not fit its segment (a narrow screen) is left out: the tooltips have the numbers
  const fitLabels = () => { for (const b of bars) for (const sp of b.querySelectorAll(".seg.lab > span")) { sp.hidden = false; sp.hidden = sp.parentNode.scrollWidth > sp.parentNode.clientWidth + 1; } };
  fitLabels();
  if ("ResizeObserver" in window) new ResizeObserver(fitLabels).observe($("stagebars")); else addEventListener("resize", fitLabels);
  for (const k of used) {
    $("legend").append(h("div", { class: "item" }, h("span", { class: "sw k-" + k.id }), h("span", { text: k.label }), h("span", { class: "w", text: cap(k.what) + "." })));
  }
  {
    const t = HS.timings, kk = t.kinds, sp = kk.setup + kk.scf + kk.gradient;
    const parts = [kk.reference > 0 ? "the reference calculation took " + dur(kk.reference) : "", kk.response > 0 ? "the perturbations and the response " + dur(kk.response) : "",
      kk.explicit > 0 ? "the explicit second derivatives " + dur(kk.explicit) : "", kk.other > 0 ? "other named phases " + dur(kk.other) : "",
      sp > 0 ? "the energy and gradient of the result " + dur(sp) : ""].filter(Boolean);
    const notes = []; PM.forEach((p) => p.m.hessian.timings.notes.forEach((n) => notes.push(p.m.label + ": " + n)));
    put("time-groups", "In the " + D.model.label + " Hessian call (" + dur(t.total) + "), " + list(parts) + "; " + dur(kk.unattributed) + " is not attributed. " +
      "The time at the right of a bar is the wall time the tour measured around the call; the bar itself is drawn from the seconds axtb reported, which leave out a little work outside its engine." +
      (notes.length ? " Note: " + notes.join("; ") + "." : ""));
  }
  $("keys-summary").textContent = "All " + nKeys + " timing keys of the Hessian calls and how they were counted";
  const tb = h("tbody");
  for (const p of PM) {
    const t = p.m.hessian.timings, order = D.kinds.map((k) => k.id);
    const rows = t.rows.slice().sort((a, b) => order.indexOf(a.kind || KIND_OF(t, a)) - order.indexOf(b.kind || KIND_OF(t, b)) || (a.kind === null) - (b.kind === null) || b.seconds - a.seconds);
    for (const r of rows) {
      tb.append(h("tr", null, h("td", { text: p.m.label }), h("td", null, h("code", { text: r.key })), h("td", { class: "n", text: (1000 * r.seconds).toFixed(3) }),
        h("td", null, r.kind ? h("span", { class: "sw k-" + r.kind }) : null, r.kind ? KIND[r.kind].label : "Part of "), r.kind ? null : null));
      if (!r.kind) tb.lastChild.lastChild.append(h("code", { text: r.part_of }), " (not added again)");
    }
    if (t.raw["hessian:total"] !== undefined) tb.append(h("tr", null, h("td", { text: p.m.label }), h("td", null, h("code", { text: "hessian:total" })), h("td", { class: "n", text: (1000 * t.raw["hessian:total"]).toFixed(3) }), h("td", { text: "The Hessian as a whole (its phases are counted above)" })));
    tb.append(h("tr", null, h("td", { text: p.m.label }), h("td", null, h("code", { text: "total" })), h("td", { class: "n", text: (1000 * t.total).toFixed(3) }), h("td", { text: "The whole call; not attributed: " + (1000 * t.kinds.unattributed).toFixed(3) + " ms" })));
  }
  function KIND_OF(t, r) { const parent = t.rows.find((q) => q.key === r.part_of); return parent && parent.kind ? parent.kind : "other"; }
  $("keys-table").append(h("table", null, h("thead", null, h("tr", null, h("th", { text: "Method" }), h("th", { text: "Key" }), h("th", { class: "n", text: "Milliseconds" }), h("th", { text: "Counted as" }))), tb));
}

// ---------------------------------------------------------------- in water
{
  const wet = PM.filter((p) => p.m.water);
  if (wet.length) {
    const cell = (cls, text) => h("div", { class: cls, text: text });
    const kv = h("div", { class: "kv" });
    wet.forEach((p, j) => {
      const w = p.m.water;
      kv.append(h("div", { class: "head", style: j ? null : "padding-top:0;border-top:0" }, h("span", { class: "sw m" + Math.min(p.ci, 3) }), p.m.label,
        h("small", { text: w.correction ? "  with GFN2-xTB’s ALPB solvation energy added" : "  with the ALPB implicit solvent" })),
        cell("", "Gas phase"), cell("n", fx(w.gas_energy, 6) + " Eh"), cell("n t", dur(w.gas_wall_s)),
        cell("", "In water"), cell("n", fx(w.energy, 6) + " Eh"), cell("n t", dur(w.wall_s)),
        cell("big", "Difference"), cell("n big", fx(w.delta_kcal_mol, 2) + " kcal/mol"), cell("n t", ""));
    });
    $("water-card").append(kv);
    const own = wet.find((p) => !p.m.water.correction), add = wet.find((p) => p.m.water.correction);
    put("water-intro", "The same molecule in water, as an implicit solvent: the molecule sits in a cavity inside a continuum, and no water molecules are added. " +
      "Each pair is two energy calculations at the same geometry, the method’s gas-phase structure; nothing was relaxed in the solvent.");
    put("water-note", (own ? "GFN2-xTB has its own implicit solvent, ALPB (`\"solvent\": {\"name\": \"water\"}`): the difference is its solvation free energy at this geometry, in the reference state `" + (own.m.water.state || "gsolv") + "`. " : "") +
      (add ? add.m.label + " has no implicit solvent of its own. With `\"solvent\": {\"name\": \"water\", \"correction\": \"gfn2\"}` axtb adds GFN2-xTB’s solvation energy at the same geometry, as one calculation" +
        (add.m.water.definition ? ": `" + add.m.water.definition + "`" : "") + ". " : "") +
      (own && add ? "Both differences are GFN2-xTB’s ALPB energy; " + (Math.abs(own.m.water.delta_kcal_mol - add.m.water.delta_kcal_mol) > 5e-3 ? "they are not equal because each method is at its own structure. " : "the two methods have the same geometry here, so they are the same number. ") : "") +
      (PM.some((p) => p.m.kind === "ff") ? "GFN-FF has no implicit solvent in axtb. " : "") +
      "More: [g-xTB in implicit solvent](" + K.solvent + ").");
  } else {
    put("water-intro", isFF && PM.length === 1 ? "axtb has no implicit solvent for GFN-FF." : "The energies in water are missing because those steps failed (see the messages at the top of the page).");
    $("water-card").remove();
    $("water-note").remove();
  }
}

// ---------------------------------------------------------------- the code
function showCode(el, text) {
  el.replaceChildren();
  for (const line of text.replace(/\n+$/, "").split("\n")) {
    const k = line.search(/(^|\s)#/);
    if (k < 0) el.append(line + "\n");
    else { el.append(line.slice(0, k)); el.append(h("span", { class: "c", text: line.slice(k) })); el.append("\n"); }
  }
}
showCode($("code-main"), D.code);
put("code-intro", "These are the lines the tour ran for the " + D.model.label + " vibrational analysis. They run as they are in the folder that contains `" + M.xyz_file + "`.");
put("code-more", "The other calculations of the tour are the same call with another method, calctype or keyword. These lines continue the ones above and show each kind" +
  (PM.some((p) => p.m.rmsd_to_main_angstrom > 1e-4) ? " (they use `mol` for every method; the tour gave each method its own structure)" : "") + ":");
showCode($("code-rest"), D.code_more);
$("copy").addEventListener("click", () => {
  const done = () => { $("copy").textContent = "Copied"; setTimeout(() => { $("copy").textContent = "Copy"; }, 1500); };
  const fallback = () => { const r = document.createRange(); r.selectNodeContents($("code-main")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); try { document.execCommand("copy"); done(); } catch (e) { /* the text is selected */ } };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(D.code).then(done, fallback); else fallback();
});

// ---------------------------------------------------------------- what next
{
  const items = [
    "Run the tour on your own molecule: `python axtb_tour.py --xyz molecule.xyz`, with `--charge` and `--multiplicity` for ions and radicals. Frequencies mean something only at a minimum of the same method: add `--relax` to relax the structure with each method first (it needs [the package qcopt](" + K.qcopt + ")).",
    "Change one thing in the code above: another method (`gfn2`, `gfnff`, `gxtb-v1.1`), a `gradient` instead of a `hessian`, a solvent, bond orders with `\"output\": {\"bond_orders\": True}`, or several temperatures for the thermochemistry with `\"freq\": {\"temperature\": [298.15, 350.0]}`.",
    "One molecule at many geometries (an optimization, a scan, a reaction path): `axtb.Session` keeps the method’s set-up and starts each SCF from the wavefunction of the geometry before.",
    "Many molecules: run them side by side with one thread each. A calculation never uses more threads than it is given, and a small one uses one: [threads in the Python reference](" + K.threads + ").",
    "The command-line program `axtb` (JSON in and out) is not in the Python package: it is in the archives attached to [each release on GitHub](" + K.releases + ").",
    "Read [the Python reference](" + K.python + ") and [how axtb was checked against the reference programs](" + K.validation + ").",
    "If something does not work, or you need a method or a feature, [open an issue](" + K.issues + ").",
  ];
  for (const t of items) { const li = h("li"); li.innerHTML = rich(t); $("next-list").append(li); }
  put("limits", "What axtb does not do today: GFN1-xTB, periodic systems, external electric fields and point charges, the CPCM-X solvent model, an implicit solvent for GFN-FF, molecular dynamics, and GPUs. [The roadmap](" + K.roadmap + ") says what is planned.");
}

// ---------------------------------------------------------------- footer
{
  const v = D.versions, mc = D.machine;
  const p1 = h("p"), p2 = h("p");
  p1.innerHTML = rich("Written by `axtb_tour.py` " + D.tour.version + " on " + D.tour.generated + " with axtb " + v.axtb + (v.numerics ? " (numerics " + v.numerics + ")" : "") +
    ", qcdata " + v.qcdata + (v.qcopt ? ", qcopt " + v.qcopt : "") + ", numpy " + v.numpy + " and Python " + v.python + ", on " + mc.os + " " + mc.machine + (mc.libc ? " (" + mc.libc + ")" : "") +
    ", with " + count(mc.cpus_available, "CPU") + " available" + (mc.physical_cores_available && mc.physical_cores_available !== mc.cpus_available ? " (" + count(mc.physical_cores_available, "physical core") + ")" : "") +
    ". Command: `" + D.tour.command + "`.");
  p2.innerHTML = rich("axtb is open source (LGPL-3.0-or-later): [github.com/atomsforhumanity/axtb](" + K.repo + "). The design of this page follows the tour of [linus](https://github.com/atomsforhumanity/linus).");
  $("footer").append(p1, p2);
}

// ---------------------------------------------------------------- start
setMethod(st.k);
setPlay(st.playing);
vibView.refresh("own");
load3Dmol();
requestAnimationFrame((t) => { lastT = t; requestAnimationFrame(tick); });
let lastW = $("spectrum").clientWidth;
const resized = () => { const w = $("spectrum").clientWidth; if (w !== lastW) { lastW = w; drawSpectrum(); } };
if ("ResizeObserver" in window) new ResizeObserver(resized).observe($("spectrum")); else addEventListener("resize", resized);
})();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    sys.exit(main())
