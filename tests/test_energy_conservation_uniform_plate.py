"""
Energy conservation for a lossless air–steel–air single-layer plate.
Uses StructureBuilder to assemble the chain and multilayer_smatrix.compute_RTA
(with new signature) to compute R/T/A. Verifies R+T+A≈1 and A≈0.
"""
from __future__ import annotations
import numpy as np

# Ensure project root available for direct run
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from Structure_builder import StructureBuilder
from multilayer_smatrix import compute_RTA


def test_energy_conservation_lossless_uniform_plate():
    # 1) Physical parameters
    rho_air = 1.2
    c_air = 340.0
    rho_steel = 7850.0
    cL_steel = 5900.0
    d = 2e-3

    Z_air = rho_air * c_air
    Z_steel = rho_steel * cL_steel

    # 2) Frequency axis
    f_min, f_max, n_point = 0.1e6, 5.0e6, 20001
    f = np.linspace(f_min, f_max, n_point)
    omega = 2.0 * np.pi * f

    # 3) Assemble air–steel–air with no attenuation
    sb = StructureBuilder(omega)
    sb.add_interface(Z_air, Z_steel)
    sb.add_layer(c_p=cL_steel, d=d, causal=False)
    sb.add_interface(Z_steel, Z_air)
    S11, S12, S21, S22 = sb.build()

    # 4) Compute R/T/A using (S11, S21, ZL, ZR) signature (L=R=air)
    R, T, A = compute_RTA(S11, S21, Z_air, Z_air)
    energy_residual = R + T + A - 1.0

    max_resid = np.max(np.abs(energy_residual))
    max_A = np.max(A)

    # Diagnostics (printed when assert fails under -s, otherwise captured)
    if not (max_resid < 1e-3 and max_A < 1e-4):
        print("max |R+T+A-1|:", max_resid)
        print("max A:", max_A)

    assert max_resid < 1e-3, "Energy conservation broken in lossless case"
    assert max_A < 1e-4, "Absorption A should be ~0 in lossless case"

