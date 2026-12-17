# Examples

Run an example from the repository root with the package installed, for example:

```powershell
python examples/inertia_relief.py
```

## Start here

| Script | Shows |
|---|---|
| [Quick start](../README.md#quick-start) | Beam and plate models, linear, modal and nonlinear solves |
| [static_batch_supported.py](static_batch_supported.py) | Many load cases on one supported model, with bounded envelopes |
| [static_batch_free_free.py](static_batch_free_free.py) | Balanced histories on a free-free model |
| [inertia_relief.py](inertia_relief.py) | A free bar that accelerates under an end force |
| [beam_shell_coupling.py](beam_shell_coupling.py) | An eccentric beam-shell connection through the public API |

## Development examples

Each script's first line says what it runs and whether it has been verified.
"Development", "experimental" and "UNVERIFIED" mean what they say: the script is
not evidence of qualification.

| Files | Subject | Guide |
|---|---|---|
| `general_contact_*.py` | One contact profile each. Start with `general_contact_planar_plate.py`, then `general_contact_guided_pair.py`. | [Static candidate](../docs/GENERAL_CONTACT_STATIC_CANDIDATE.md), [capabilities](../docs/GENERAL_CONTACT_CAPABILITIES.md) |
| `elastic_sphere_*.py` | Elastic sphere pressed on a stiffened panel | [Elastic sphere](../docs/ELASTIC_SPHERE_STIFFENED_PANEL.md) |
| `stiffened_shell_ge_*.py`, `stiffened_shell_native_*.py`, `stiffened_shell_coupled_*.py`, `stiffened_shell_bl5_staged.py`, `stiffened_shell_footprint_chart_restart.py`, `stiffened_shell_nodal_rigid_footprint.py` | Shells with native beams | [Stiffened shell](../docs/STIFFENED_SHELL_EXPERIMENTAL.md) |
| `stiffened_shell_b2_*.py` | Shells with two-node beams at physical points | [Stiffened shell](../docs/STIFFENED_SHELL_EXPERIMENTAL.md) |
| `native_*.py`, `r8_ge_*.py` | Native beam dynamics and histories, with independent references (`*_reference.py`) | [Native workflows](../docs/GE_BEAM3_NATIVE_WORKFLOWS.md) |
| `native_vibration_*_acceptance_*.json` | Recorded acceptance data for the vibration examples | |
| [sestra_verification/](sestra_verification/) | Input files for the SESTRA comparison | [SESTRA comparisons](../docs/SESTRA_LINEAR_VERIFICATION.md) |
