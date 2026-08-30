"""Physics track F2 -- ground-truth NS residual diagnostic.

Before adding a physics (NS-residual) loss we must know whether the CFD data it would be
applied to is itself PDE-consistent AT THIS RESOLUTION. We compute the steady incompressible
Navier--Stokes residual of the GROUND-TRUTH (v, p) fields using the same LSQ stencils that
the physics loss would use (validated to ~0% on analytic Poiseuille, F1).

Interpretation:
  * continuity |div v| / (U/D)  -- a pressure-unit-independent check of how divergence-free
    the sampled data is. Small => data is genuinely incompressible at this resolution.
  * momentum |residual| relative to the terms it balances (|grad p|, |(v.grad)v|, |nu lap v|)
    -- the achievable "noise floor". A physics loss cannot push the model's residual below
    this without fighting the data (mesh coarseness, 30k downsampling, steady assumption).

Fields (working-set npz): interior[:, :3]=xyz[m], [:,3]=kinematic p[m^2/s^2], [:,4:7]=v[m/s].
Viscosity mu = sample['m'] (Pa.s); rho = 1060 (blood); nu = mu/rho.
"""
import os, sys, glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scipy.spatial import cKDTree                                   # noqa: E402
from src.physics import derivative_stencils, ns_residual_np        # noqa: E402

RHO = 1060.0


def diagnose(path, k=48, n_coll=4000, seed=0):
    d = np.load(path, allow_pickle=True)
    I = d["interior"]
    xyz, p, v = I[:, :3], I[:, 3].copy(), I[:, 4:7].copy()
    mu = float(d["m"]); nu = mu / RHO
    U = float(np.linalg.norm(d["inlet"][:, 4:7], axis=1).mean()) + 1e-12
    D = float(d["Re"]) * mu / (RHO * U)                             # implied hydraulic diameter

    # distance of each interior node to the wall (metres)
    dw = cKDTree(d["wall"][:, :3]).query(xyz, k=1)[0]

    # collocation: interior nodes with a genuine 3-D neighbourhood (skip the cloud's
    # outer shell where the stencil would be one-sided). Require the k-NN ball radius to be
    # small vs the local wall distance so the fit is not dominated by one-sided sampling.
    rng = np.random.default_rng(seed)
    cand = np.where(dw > 3.0 * np.median(cKDTree(xyz).query(xyz[:3000], k=2)[0][:, 1]))[0]
    coll = rng.choice(cand, min(n_coll, len(cand)), replace=False)

    idx, Wg, Wl = derivative_stencils(xyz[coll], xyz, k=k)
    mom, cont = ns_residual_np(v, p, idx, Wg, Wl, nu=nu)

    # individual momentum-term magnitudes at the collocation points
    vg = v[idx]; pg = p[idx]
    J = np.einsum("ndk,nkc->ncd", Wg, vg)
    conv = np.einsum("nd,ncd->nc", v[idx[:, 0]], J)
    gp = np.einsum("ndk,nk->nd", Wg, pg)
    lap = np.einsum("nk,nkc->nc", Wl, vg)
    nconv = np.linalg.norm(conv, axis=1)
    ngp = np.linalg.norm(gp, axis=1)
    nvisc = nu * np.linalg.norm(lap, axis=1)
    nres = np.linalg.norm(mom, axis=1)
    term = np.maximum.reduce([nconv, ngp, nvisc])                  # dominant balancing term
    mom_rel = nres / (term + 1e-30)
    cont_rel = np.abs(cont) / (U / D)

    dwc = dw[coll]
    return dict(name=str(d["name"]) if "name" in d.files else os.path.basename(path),
                Re=float(d["Re"]), mu=mu, U=U, D=D,
                mom_rel=mom_rel, cont_rel=cont_rel, dwc=dwc,
                nconv=nconv, ngp=ngp, nvisc=nvisc, nres=nres)


def main():
    fs = sorted(glob.glob(os.path.join(ROOT, "working_set", "*.npz")))
    # sample a spread of geometries and all three viscosities
    pick = fs[:: max(1, len(fs) // 12)][:12]
    print(f"diagnosing {len(pick)} samples (of {len(fs)})  [rho={RHO}]\n")
    print(f"{'sample':22s} {'Re':>6s} {'mu':>6s} | {'|divv|/(U/D)':>13s} | "
          f"{'|mom|/term med':>14s} {'p95':>6s} | dominant terms (conv/gradp/visc, med)")
    allc, allm, alldw = [], [], []
    for f in pick:
        r = diagnose(f)
        allc.append(r["cont_rel"]); allm.append(r["mom_rel"]); alldw.append(r["dwc"])
        print(f"{r['name'][:22]:22s} {r['Re']:6.1f} {r['mu']:6.4f} | "
              f"{np.median(r['cont_rel'])*100:12.2f}% | "
              f"{np.median(r['mom_rel'])*100:13.1f}% {np.percentile(r['mom_rel'],95)*100:5.0f}% | "
              f"{np.median(r['nconv']):.2g}/{np.median(r['ngp']):.2g}/{np.median(r['nvisc']):.2g}")

    cont = np.concatenate(allc); mom = np.concatenate(allm); dw = np.concatenate(alldw)
    print("\n--- pooled ---")
    print(f"continuity |div v|/(U/D):  median {np.median(cont)*100:.2f}%  p95 {np.percentile(cont,95)*100:.2f}%")
    print(f"momentum   |res|/|term| :  median {np.median(mom)*100:.1f}%  p95 {np.percentile(mom,95)*100:.1f}%")
    # distance-to-wall bins (near-wall governs WSS and is worst-resolved by downsampling)
    qs = np.quantile(dw, [0, .25, .5, .75, 1.0])
    print("\ndist-to-wall bins (mm) : median momentum |res|/|term|,  continuity |div v|/(U/D)")
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (dw >= lo) & (dw <= hi)
        print(f"  [{lo*1e3:5.2f},{hi*1e3:5.2f}]  n={m.sum():5d}  mom {np.median(mom[m])*100:6.1f}%   "
              f"cont {np.median(cont[m])*100:6.2f}%")

    print("\n[readout] The momentum median is the residual 'noise floor'; a physics loss that "
          "drives\nthe model below it would be fighting data discretization, not learning physics.")


if __name__ == "__main__":
    main()
