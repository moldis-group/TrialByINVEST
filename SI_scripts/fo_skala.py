#!/usr/bin/env python3
"""FO-Skala@PBE or FO-Skala@Skala; choose donor on command line."""
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("donor", choices=["PBE", "Skala"])
G = parser.parse_args().donor
import os
from pathlib import Path
import numpy as np
import torch
from pyscf import gto, dft, scf, lib
from skala.pyscf import SkalaRKS, SkalaUKS
from skala.functional import load_functional

EV = 27.211386245988
threads = int(os.environ.get("NTHREADS", "4"))
lib.num_threads(threads)
torch.set_num_threads(threads)
model = load_functional("skala-1.1")

xyz = Path(__file__).with_name("heptazine.xyz").read_text().splitlines()
mol = gto.M(atom="\n".join(xyz[2:2+int(xyz[0])]), unit="Angstrom",
            basis="aug-cc-pVDZ", charge=0, spin=0, symmetry=False,
            max_memory=8000, verbose=4)

def make_mf(mol, method="Skala", unrestricted=False):
    if method == "PBE":
        mf = dft.RKS(mol)
        mf.xc = "PBE"
    else:
        cls = SkalaUKS if unrestricted else SkalaRKS
        mf = cls(mol, xc=model, with_dftd3=False, with_density_fit=False)
    mf.grids.level = 5
    mf.grids.radii_adjust = None
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = 1e-9
    mf.conv_tol_grad = 1e-5
    mf.max_cycle = 200
    mf.diis_space = 12
    return mf


def run_scf(mf, label, dm=None):
    print("\nSCF:", label, flush=True)
    mf.kernel(dm0=dm)
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise RuntimeError(f"{label}: SCF not converged or nonfinite energy")
    return float(mf.e_tot)


gs = make_mf(mol, G)
E0_G = run_scf(gs, G + " S0")
C = gs.mo_coeff
occ = gs.mo_occ
if not np.all(np.isin(occ, [0, 2])):
    raise RuntimeError("Expected closed-shell integer occupations")
h = np.flatnonzero(occ == 2)[-1]
l = np.flatnonzero(occ == 0)[0]
Cs = np.stack([C, C])
base = np.stack([occ/2, occ/2])
# Promote a beta electron for M; beta to alpha for T.
om, ot = base.copy(), base.copy()
om[1, h], om[1, l] = 0, 1
ot[1, h], ot[0, l] = 0, 1
mm, mt = mol.copy(), mol.copy()
mm.spin, mt.spin = 0, 2
m = make_mf(mm, unrestricted=True)
t = make_mf(mt, unrestricted=True)
dmM = m.make_rdm1(Cs, om)
dmT = t.make_rdm1(Cs, ot)
S = gs.get_ovlp()
for mf, dm in [(m, dmM), (t, dmT)]:
    if not np.allclose(np.einsum("sij,ji->s", dm, S), mf.mol.nelec):
        raise RuntimeError("Incorrect spin electron counts")
if not np.allclose(dmM.sum(axis=0), dmT.sum(axis=0), atol=1e-10, rtol=0):
    raise RuntimeError("Frozen total density mismatch")

def energy(mf, dm):
    h1 = mf.get_hcore()
    v = mf.get_veff(mf.mol, dm)
    e = float(mf.energy_tot(dm=dm, h1e=h1, vhf=v))
    if not np.isfinite(e):
        raise RuntimeError("Nonfinite frozen energy")
    return e

# No excited-state kernel() calls: evaluate the frozen densities.
E0 = energy(m, m.make_rdm1(Cs, base))
EM = energy(m, dmM)
ET = energy(t, dmT)
if G == "Skala" and abs(E0-E0_G) > 1e-5:
    raise RuntimeError("Restricted/unrestricted S0 energy mismatch")
label = f"FO-Skala@{G}"

# Multiplet-sum approximation and vertical excitation energies.
ES = 2*EM - ET
S1, T1 = (ES-E0)*EV, (ET-E0)*EV
gap = 2*(EM-ET)*EV
print("\n" + "="*60)
print(label)
print(f"HOMO -> LUMO    : {h+1} -> {l+1}")
print(f"Donor SCF S0    : {E0_G: .12f} Eh")
print(f"S0 total        : {E0: .12f} Eh")
print(f"M  total        : {EM: .12f} Eh")
print(f"S1 total        : {ES: .12f} Eh")
print(f"T1 total        : {ET: .12f} Eh")
print(f"S1 excitation   : {S1: .9f} eV")
print(f"T1 excitation   : {T1: .9f} eV")
print(f"S1 - T1         : {gap:+.9f} eV ({1000*gap:+.6f} meV)")
print(f"INVEST          : {gap < 0}")
print("="*60)
