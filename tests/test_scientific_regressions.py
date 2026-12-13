"""Regression tests for scientific, validation, and lifecycle audit fixes (v0.2.2)."""

import numpy as np
import pytest

from lammps_input_generator import cell, mdff, topology, writer


def _minimal_box(lengths=(20.0, 20.0, 5.0), tilts=(0.0, 4.0, 0.0)):
    return cell.LammpsBox(
        lo=np.zeros(3),
        lengths=np.array(lengths, dtype=float),
        tilts=np.array(tilts, dtype=float),
        pbc=(True, True, True),
        positions=np.array([[1.0, 1.0, 1.0]]),
        images=np.zeros((1, 3), dtype=int),
    )


def _minimal_topo(mass=12.011, kind="molecular"):
    return topology.LammpsTopology(
        kind=kind,
        elements=["C"],
        atom_types=[topology.AtomType(mass=mass, epsilon=0.1, sigma=3.4, element="C", label="c3")],
        atom_type=[0],
        charges=[0.0],
        mol_ids=[1],
    )


def test_triclinic_tilt_validation_uses_lx_and_ly_not_lz():
    """LAMMPS checks |xy|<=lx/2, |xz|<=lx/2, |yz|<=ly/2 (not |xz|+|yz|<=lz/2)."""
    topo = _minimal_topo()
    # Flat slab: lx=20, ly=20, lz=5, xz=4 -> valid (4 <= 10)
    box_ok = _minimal_box(lengths=(20.0, 20.0, 5.0), tilts=(0.0, 4.0, 0.0))
    issues = writer.validate(topo, box_ok, writer.default_settings())
    assert not any("strongly skewed" in msg for _, msg in issues)

    # Tall skewed box: lx=5, ly=5, lz=50, xz=4 -> skewed (4 > 2.5)
    box_bad = _minimal_box(lengths=(5.0, 5.0, 50.0), tilts=(0.0, 4.0, 0.0))
    issues = writer.validate(topo, box_bad, writer.default_settings())
    assert any("strongly skewed" in msg for _, msg in issues)


def test_nvt_npt_zero_temperature_and_zero_mass_are_errors():
    box = _minimal_box(tilts=(0.0, 0.0, 0.0))
    s = writer.default_settings()
    s["ensemble"] = "nvt"
    s["temperature"] = 0.0
    issues = writer.validate(_minimal_topo(), box, s)
    assert any(lvl == "ERROR" and "temperature" in msg for lvl, msg in issues)

    s["temperature"] = 300.0
    issues_mass = writer.validate(_minimal_topo(mass=0.0), box, s)
    assert any(lvl == "ERROR" and "mass" in msg for lvl, msg in issues_mass)


def test_mdff_rejects_nan_and_invalid_settles():
    base = {
        "format": "moleditpy-mdff",
        "version": 1,
        "molecule_types": [
            {
                "name": "W",
                "atoms": [
                    {"name": "O", "element": "O", "type": "OW", "charge": -0.8, "mass": 16.0, "sigma": 0.3, "epsilon": 0.6},
                    {"name": "H1", "element": "H", "type": "HW", "charge": 0.4, "mass": 1.0, "sigma": 0.0, "epsilon": 0.0},
                    {"name": "H2", "element": "H", "type": "HW", "charge": 0.4, "mass": 1.0, "sigma": 0.0, "epsilon": 0.0},
                ],
                "settles": [{"i": 0, "doh": 0.0, "dhh": 0.15}],
            }
        ],
        "system": [{"type": "W", "atom_offset": 0, "count": 1}],
    }
    with pytest.raises(mdff.MdffError, match="settles"):
        mdff.parse_mdff(base)

    base["molecule_types"][0]["settles"] = []
    base["molecule_types"][0]["atoms"][0]["charge"] = float("nan")
    with pytest.raises(mdff.MdffError, match="finite"):
        mdff.parse_mdff(base)


def test_units_metal_does_not_silently_clamp_neighbor_skin():
    box = _minimal_box(tilts=(0.0, 0.0, 0.0))
    topo = _minimal_topo(kind="other")
    s = writer.default_settings()
    s["units"] = "metal"
    s["neighbor_skin"] = 3.5
    s["other_potential_file"] = "my potential.tersoff"
    text = writer.write_input_script(topo, box, s)
    assert "neighbor        3.5 bin" in text
    assert '"my potential.tersoff"' in text
