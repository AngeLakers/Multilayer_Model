# -*- coding: utf-8 -*-
"""Example usage for `StructureBuilder`.

This was previously embedded in `Structure_builder.py` under `if __name__ == "__main__"`.
It's now kept here so the core module stays import-safe and only exposes reusable APIs.

Run it directly (optional):
    python -m test.example_structure_builder_usage
"""

import numpy as np

from Structure_builder import StructureBuilder, db_cm_MHzn_to_Np_m


def main() -> None:
    f = np.arange(0.1e6, 3.0e6 + 1e3, 1e3)
    w = 2.0 * np.pi * f

    # impedances (examples)
    Z_water = 1000.0 * 1480.0
    Z_rubber = 1100.0 * 1600.0
    Z_metal = 2780.0 * 6320.0

    sb = StructureBuilder(w)
    sb.add_interface(Z_water, Z_rubber)
    sb.add_layer(c_p=1600.0, d=1e-3, causal=False)
    sb.add_adhesive_auto(
        Z_rubber,
        Z_metal,
        thickness=80e-6,
        rho=1200.0,
        E_storage=2.0e9,
        tan_delta=0.08,
        c_p=2000.0,
        alpha0=db_cm_MHzn_to_Np_m(0.5, 1.2, 1.0),
        n=1.2,
        f0_Hz=1.0e6,
        kd_thresh=0.1,
    )
    sb.add_layer(c_p=6320.0, d=1e-3, causal=False)

    S_tot = sb.build()
    Gamma_in = sb.gamma_in(S_tot)
    print("Gamma_in shape:", Gamma_in.shape)


if __name__ == "__main__":
    main()

