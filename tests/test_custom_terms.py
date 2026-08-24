"""
Unit tests for user-defined force-field terms in the standalone optimizer.
"""

import tempfile

import numpy as np
import pytest
from unittest.mock import Mock

from molbar.constraints.custom_terms import _apply_custom_terms
from molbar.molecule.molecule import Molecule
from molbar.utils.optimizer import optimize_geometry

_ETHENE_XYZ = """6

C          1.06118        0.07024        0.05178
C          2.39689        0.07024        0.05178
H          0.50142        0.54511        0.85145
H          0.50142       -0.40462       -0.74789
H          2.95664        0.54511        0.85145
H          2.95664       -0.40462       -0.74789
"""

with tempfile.NamedTemporaryFile(mode="w", suffix=".xyz", delete=False) as _f:
    _f.write(_ETHENE_XYZ)
ETHENE = _f.name


def _mock_mol():
    mol = Mock(spec=Molecule)
    mol.n_atoms = 6
    mol.bond_constraints = [
        {"nodes": np.array([0, 1]), "distance": 1.50},
        {"nodes": np.array([1, 2]), "distance": 1.40},
    ]
    mol.angle_constraints = [{"nodes": np.array([0, 1, 2]), "angle": 120.0 * np.pi / 180.0}]
    mol.dihedral_constraints = [{"nodes": np.array([0, 1, 2, 3]), "dihedral": 0.0}]
    return mol


def _distance(geometry, i, j):
    return float(np.linalg.norm(geometry[i] - geometry[j]))


class TestApplyCustomTerms:
    """Merge semantics: override matching terms, append new ones."""

    def test_no_terms_is_a_no_op(self):
        mol = _mock_mol()
        assert _apply_custom_terms(mol) == {"bonds": (0, 0), "angles": (0, 0), "dihedrals": (0, 0)}
        assert mol.bond_constraints[0]["distance"] == pytest.approx(1.50)

    def test_override_replaces_value_and_leaves_others_alone(self):
        mol = _mock_mol()
        changes = _apply_custom_terms(mol, custom_bonds=[{"atoms": [0, 1], "distance": 2.4}])
        assert changes["bonds"] == (1, 0)
        assert len(mol.bond_constraints) == 2
        assert mol.bond_constraints[0]["distance"] == pytest.approx(2.4)
        assert mol.bond_constraints[1]["distance"] == pytest.approx(1.40)

    def test_reversed_atom_order_matches_existing_term(self):
        mol = _mock_mol()
        changes = _apply_custom_terms(mol, custom_bonds=[{"atoms": [1, 0], "distance": 2.4}])
        assert changes["bonds"] == (1, 0)
        assert len(mol.bond_constraints) == 2

    def test_unknown_atom_pair_is_appended(self):
        mol = _mock_mol()
        changes = _apply_custom_terms(mol, custom_bonds=[{"atoms": [3, 4], "distance": 1.9}])
        assert changes["bonds"] == (0, 1)
        np.testing.assert_array_equal(mol.bond_constraints[-1]["nodes"], [3, 4])

    def test_angles_and_dihedrals_converted_to_radians(self):
        mol = _mock_mol()
        _apply_custom_terms(
            mol,
            custom_angles=[{"atoms": [0, 1, 2], "angle": 90.0}],
            custom_dihedrals=[{"atoms": [0, 1, 2, 3], "dihedral": 180.0}],
        )
        assert mol.angle_constraints[0]["angle"] == pytest.approx(np.pi / 2)
        assert mol.dihedral_constraints[0]["dihedral"] == pytest.approx(np.pi)

    @pytest.mark.parametrize("term,match", [
        ({"atoms": [0, 1]}, "need an 'atoms' and a 'distance' key"),
        ({"atoms": [0, 1, 2], "distance": 1.5}, "2 distinct atoms"),
        ({"atoms": [2, 2], "distance": 1.5}, "2 distinct atoms"),
        ({"atoms": [0, 99], "distance": 1.5}, "out of range"),
        ({"atoms": [0, 1], "distance": -1.0}, "must be positive"),
    ])
    def test_rejects_malformed_terms(self, term, match):
        with pytest.raises(ValueError, match=match):
            _apply_custom_terms(_mock_mol(), custom_bonds=[term])


class TestOptimizerIntegration:
    """End-to-end through optimize_geometry on a real structure."""

    def test_custom_bond_reaches_requested_length(self):
        _, _, baseline, *_ = optimize_geometry(file=ETHENE, verbose=False)
        converged, _, geometry, *_ = optimize_geometry(
            file=ETHENE, custom_bonds=[{"atoms": [0, 1], "distance": 2.20}], verbose=False
        )
        assert converged
        assert _distance(baseline, 0, 1) < 2.0
        # k_bonds is stiff relative to the other terms, so the target is met.
        assert _distance(geometry, 0, 1) == pytest.approx(2.20, abs=1e-2)

    def test_bond_between_unbonded_atoms_is_added(self):
        converged, _, geometry, *_ = optimize_geometry(
            file=ETHENE, custom_bonds=[{"atoms": [2, 4], "distance": 1.10}], verbose=False
        )
        assert converged
        assert _distance(geometry, 2, 4) == pytest.approx(1.10, abs=5e-2)

    def test_rejects_combination_with_custom_energy_function(self):
        with pytest.raises(ValueError, match="cannot be combined"):
            optimize_geometry(
                file=ETHENE,
                custom_bonds=[{"atoms": [0, 1], "distance": 1.5}],
                energy_func=lambda x: 0.0,
                gradient_func=lambda x: np.zeros_like(x),
                hessian_func=lambda x: np.eye(x.size),
                verbose=False,
            )

    def test_default_behaviour_unchanged(self):
        _, energy_a, geometry_a, *_ = optimize_geometry(file=ETHENE, verbose=False)
        _, energy_b, geometry_b, *_ = optimize_geometry(
            file=ETHENE, custom_bonds=None, custom_angles=None, custom_dihedrals=None, verbose=False
        )
        assert energy_a == pytest.approx(energy_b)
        np.testing.assert_allclose(geometry_a, geometry_b)
