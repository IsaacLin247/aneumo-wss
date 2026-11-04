"""Explicit local CFD assumptions; these are not verified source-release settings."""

RHO_BLOOD = RHO = 1060.0  # kg/m^3
MU_BLOOD = MU = 0.0035  # Pa s
NU = MU / RHO
FLUID_PROVENANCE = (
    "Legacy local assumptions (rho=1060 kg/m^3, mu=0.0035 Pa s); "
    "verify against the acquired CFD release before a physics/WSS claim."
)
