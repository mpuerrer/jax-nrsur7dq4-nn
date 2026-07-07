"""Physical constants (SI units), consistent with LALSuite.

Single source of truth for the physical constants used across the package,
so that unit conversions match LALSimulation / GWSurrogate. All values equal
the corresponding ``lal.*`` constants in LALSuite 7.x.

``lal`` is only an optional dependency of the parameter-estimation submodule,
so the values are hardcoded here rather than imported, keeping the core
library dependency-light. ``tests/test_constants.py`` asserts that they still
match ``lal.*`` when LALSuite is installed, so they cannot silently drift.

Provenance:
  - ``C_SI``     : defined (exact) value of the speed of light [m/s].
  - ``GMSUN_SI`` : IAU 2015 Resolution B3 *nominal* solar mass parameter
                   G M_sun [m^3 s^-2]. (LAL adopts this nominal value; note it
                   differs by ~1.6e-8 from the legacy 1.32712442099e20.)
  - ``MSUN_SI``  : nominal solar mass [kg]      (= lal.MSUN_SI).
  - ``MTSUN_SI`` : G M_sun / c^3 [s]            (= lal.MTSUN_SI).
  - ``PC_SI``    : parsec [m]                   (= lal.PC_SI);
                   ``MPC_SI`` = 1e6 * PC_SI.
"""

C_SI: float = 299792458.0
"""Speed of light in vacuum [m/s] (exact)."""

GMSUN_SI: float = 1.3271244e20
"""Nominal solar mass parameter G M_sun [m^3 s^-2] (IAU 2015 B3)."""

MSUN_SI: float = 1.9884098706980507e30
"""Nominal solar mass [kg] (= lal.MSUN_SI)."""

MTSUN_SI: float = 4.925490947641267e-06
"""Solar mass in geometric time units, G M_sun / c^3 [s] (= lal.MTSUN_SI)."""

PC_SI: float = 3.085677581491367e16
"""Parsec [m] (= lal.PC_SI)."""

MPC_SI: float = 3.085677581491367e22
"""Megaparsec [m] (= 1e6 * PC_SI)."""
