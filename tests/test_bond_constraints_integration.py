"""
Integration tests for bond constraints module.

This module contains integration tests that test the bond constraints functionality
with realistic molecular scenarios and complete workflows.
"""

import numpy as np
import pytest
from typing import Tuple
from unittest.mock import Mock

from molbar.constraints.bond_constraints import _define_bond_constraints
from molbar.molecule.molecule import Molecule


class TestBondConstraintsIntegration:
    """Integration tests for bond constraints with realistic molecular scenarios."""

    @pytest.fixture
    def complex_organic_molecule(self):
        """Create a complex organic molecule with various bond types."""
        mol = Mock(spec=Molecule)
        # Simulate a molecule like CH3-CH2-OH (ethanol)
        # Atoms: C1, C2, O, H, H, H, H, H, H
        n_atoms = 9
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # C1-C2 bond
        mol.cn_matrix[0, 1] = mol.cn_matrix[1, 0] = 1
        # C2-O bond
        mol.cn_matrix[1, 2] = mol.cn_matrix[2, 1] = 1
        # C1-H bonds (3 hydrogens)
        for i in range(3, 6):
            mol.cn_matrix[0, i] = mol.cn_matrix[i, 0] = 1
        # C2-H bonds (2 hydrogens)  
        for i in range(6, 8):
            mol.cn_matrix[1, i] = mol.cn_matrix[i, 1] = 1
        # O-H bond
        mol.cn_matrix[2, 8] = mol.cn_matrix[8, 2] = 1
        
        mol.atomic_numbers = np.array([6, 6, 8, 1, 1, 1, 1, 1, 1])
        mol.bond_constraints = []
        return mol

    @pytest.fixture
    def benzene_ring(self):
        """Create a benzene-like ring structure."""
        mol = Mock(spec=Molecule)
        # 6 carbons in ring + 6 hydrogens
        n_atoms = 12
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # Ring C-C bonds
        for i in range(6):
            next_c = (i + 1) % 6
            mol.cn_matrix[i, next_c] = mol.cn_matrix[next_c, i] = 1
        
        # C-H bonds
        for i in range(6):
            h_idx = 6 + i
            mol.cn_matrix[i, h_idx] = mol.cn_matrix[h_idx, i] = 1
        
        # All carbons and hydrogens
        mol.atomic_numbers = np.array([6]*6 + [1]*6)
        mol.bond_constraints = []
        return mol

    @pytest.fixture
    def metal_complex(self):
        """Create a metal complex with coordination bonds."""
        mol = Mock(spec=Molecule)
        # Central metal atom coordinated to 6 ligands (octahedral)
        n_atoms = 7
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # Metal at center (index 0) connected to 6 ligands
        for i in range(1, 7):
            mol.cn_matrix[0, i] = mol.cn_matrix[i, 0] = 1
        
        # Metal has larger radius, ligands are smaller
        mol.atomic_numbers = np.array([26] + [8]*6)  # Fe + 6 O
        mol.bond_constraints = []
        return mol

    def test_complex_organic_molecule_integration(self, complex_organic_molecule):
        """Test bond constraints for a complex organic molecule."""
        _define_bond_constraints(complex_organic_molecule)
        
        # Should have 8 bonds total: C-C, C-O, 3×C-H, 2×C-H, O-H
        assert len(complex_organic_molecule.bond_constraints) == 8
        
        # Count different bond types
        cc_bonds = []  # C-C bonds (1.4 Å)
        co_bonds = []  # C-O bonds (1.3 Å)
        ch_bonds = []  # C-H bonds (1.0 Å)
        oh_bonds = []  # O-H bonds (0.9 Å)
        
        for constraint in complex_organic_molecule.bond_constraints:
            print(constraint)
            distance = constraint["distance"]
            if abs(distance - 1.5) < 1e-10:
                cc_bonds.append(constraint)
            elif abs(distance - (0.75+0.63)) < 1e-10:
                co_bonds.append(constraint)
            elif abs(distance - (0.32+0.75)) < 1e-10:
                ch_bonds.append(constraint)
            elif abs(distance - (0.32+0.63)) < 1e-10:
                oh_bonds.append(constraint)
        
        assert len(cc_bonds) == 1  # C1-C2
        assert len(co_bonds) == 1  # C2-O
        assert len(ch_bonds) == 5  # 5 C-H bonds total
        assert len(oh_bonds) == 1  # O-H
        
        # Verify all constraints have proper structure
        for constraint in complex_organic_molecule.bond_constraints:
            assert "nodes" in constraint
            assert "distance" in constraint
            assert len(constraint["nodes"]) == 2
            assert constraint["nodes"][0] < constraint["nodes"][1]

    def test_benzene_ring_integration(self, benzene_ring):
        """Test bond constraints for benzene ring structure."""
        _define_bond_constraints(benzene_ring)
        
        # Should have 12 bonds: 6 C-C (ring) + 6 C-H
        assert len(benzene_ring.bond_constraints) == 12
        
        # Count bond types
        cc_bonds = [c for c in benzene_ring.bond_constraints if abs(c["distance"] - 1.5) < 1e-10]
        ch_bonds = [c for c in benzene_ring.bond_constraints if abs(c["distance"] - (0.75+0.32)) < 1e-10]
        
        assert len(cc_bonds) == 6  # Ring bonds
        assert len(ch_bonds) == 6  # C-H bonds
        
        # Verify ring connectivity (each carbon should be in exactly 2 C-C bonds)
        carbon_bond_count = {i: 0 for i in range(6)}
        for constraint in cc_bonds:
            for atom in constraint["nodes"]:
                if atom < 6:  # Carbon atoms are 0-5
                    carbon_bond_count[atom] += 1
        
        # Each carbon should be in exactly 2 C-C bonds
        for count in carbon_bond_count.values():
            assert count == 2

    def test_metal_complex_integration(self, metal_complex):
        """Test bond constraints for metal coordination complex."""
        _define_bond_constraints(metal_complex)
        
        # Should have 6 bonds: Metal-Ligand
        assert len(metal_complex.bond_constraints) == 6
        
        # All bonds should be metal-ligand with same distance
        expected_distance = (1.16 + 0.63)  # Fe-O
        for constraint in metal_complex.bond_constraints:
            assert abs(constraint["distance"] - expected_distance) < 1e-10
            # Metal (index 0) should be in every bond
            assert 0 in constraint["nodes"]

    def test_polymer_chain_integration(self):
        """Test bond constraints for polymer-like chain."""
        mol = Mock(spec=Molecule)
        # Linear chain of 20 atoms
        n_atoms = 20
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # Linear connectivity
        for i in range(n_atoms - 1):
            mol.cn_matrix[i, i + 1] = mol.cn_matrix[i + 1, i] = 1
        
        mol.atomic_numbers = np.array([6] * n_atoms)
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should have n-1 bonds
        assert len(mol.bond_constraints) == n_atoms - 1
        
        # All bonds should have same distance
        for constraint in mol.bond_constraints:
            assert constraint["distance"] == 1.5
        
        # Bonds should be sequential
        bonds = [tuple(constraint["nodes"]) for constraint in mol.bond_constraints]
        expected_bonds = [(i, i + 1) for i in range(n_atoms - 1)]
        assert set(bonds) == set(expected_bonds)

    def test_branched_molecule_integration(self):
        """Test bond constraints for branched molecule structure."""
        mol = Mock(spec=Molecule)
        # T-shaped molecule: central atom connected to 3 branches
        # Each branch has 2 additional atoms
        n_atoms = 10  # 1 center + 3×3 atoms in branches
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # Central atom (0) to branch starts (1, 4, 7)
        branch_starts = [1, 4, 7]
        for start in branch_starts:
            mol.cn_matrix[0, start] = mol.cn_matrix[start, 0] = 1
        
        # Each branch: start -> next -> end
        for start in branch_starts:
            for i in range(2):  # 2 additional atoms per branch
                current = start + i
                next_atom = start + i + 1
                if next_atom < n_atoms:
                    mol.cn_matrix[current, next_atom] = mol.cn_matrix[next_atom, current] = 1
        
        mol.atomic_numbers = np.array([6] * n_atoms)
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should have 9 bonds total
        assert len(mol.bond_constraints) == 9
        
        # Central atom should be in 3 bonds
        central_bonds = [c for c in mol.bond_constraints if 0 in c["nodes"]]
        assert len(central_bonds) == 3

    def test_disconnected_fragments_integration(self):
        """Test bond constraints with disconnected molecular fragments."""
        mol = Mock(spec=Molecule)
        # Two separate diatomic molecules
        mol.cn_matrix = np.array([
            [0, 1, 0, 0],  # Fragment 1: 0-1
            [1, 0, 0, 0],
            [0, 0, 0, 1],  # Fragment 2: 2-3  
            [0, 0, 1, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([1, 1, 8, 8])  # H2 and O2
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should have 2 bonds (one per fragment)
        assert len(mol.bond_constraints) == 2
        
        # Check distances
        distances = [c["distance"] for c in mol.bond_constraints]
        assert 0.64 in distances  # Fragment 1: 0.32 + 0.32
        assert 1.26 in distances  # Fragment 2: 0.63 + 0.63

    def test_workflow_integration_with_existing_constraints(self):
        """Test integration when molecule already has some constraints."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 1, 1])

        # Pre-existing constraints (e.g., from input file)
        existing_constraints = [
            {"nodes": np.array([10, 11]), "distance": 999.0},
            {"nodes": np.array([20, 21]), "distance": 888.0}
        ]
        mol.bond_constraints = existing_constraints.copy()
        
        _define_bond_constraints(mol)
        
        # Should have existing + new constraints
        assert len(mol.bond_constraints) == 4  # 2 existing + 2 new
        
        # Existing constraints should be preserved - check by comparing each field
        found_existing = []
        for existing in existing_constraints:
            for constraint in mol.bond_constraints:
                if (np.array_equal(constraint["nodes"], existing["nodes"]) and 
                    constraint["distance"] == existing["distance"]):
                    found_existing.append(existing)
                    break
        
        assert len(found_existing) == len(existing_constraints)

    def test_performance_integration_large_molecule(self):
        """Test performance with realistic large molecule."""
        mol = Mock(spec=Molecule)
        # Simulate protein-like structure: mostly linear with some branches
        n_atoms = 500
        mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=float)
        
        # Backbone connectivity
        for i in range(n_atoms - 1):
            if i % 10 != 9:  # Skip some connections for realism
                mol.cn_matrix[i, i + 1] = mol.cn_matrix[i + 1, i] = 1
        
        # Add some branching
        for i in range(0, n_atoms, 20):
            if i + 10 < n_atoms:
                mol.cn_matrix[i, i + 10] = mol.cn_matrix[i + 10, i] = 1
        
        mol.atomic_numbers = np.array([6] * n_atoms)
        mol.bond_constraints = []
        
        import time
        start_time = time.time()
        _define_bond_constraints(mol)
        end_time = time.time()
        
        # Should complete in reasonable time (< 0.5 seconds)
        assert end_time - start_time < 0.5
        
        # Should have correct number of constraints
        expected_bonds = np.sum(np.triu(mol.cn_matrix) > 0)
        assert len(mol.bond_constraints) == expected_bonds

    def test_constraint_consistency_integration(self):
        """Test that constraints are consistent across multiple runs."""
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 1, 1],
            [1, 0, 1, 0],
            [1, 1, 0, 1],
            [1, 0, 1, 0]
        ], dtype=float)
        mol.atomic_numbers = np.array([6, 6, 6, 6])
        
        results = []
        for run in range(3):
            mol.bond_constraints = []
            _define_bond_constraints(mol)
            
            # Store sorted results for comparison
            constraints = []
            for c in mol.bond_constraints:
                constraint_data = (tuple(c["nodes"]), c["distance"])
                constraints.append(constraint_data)
            constraints.sort()
            results.append(constraints)
        
        # All runs should produce identical results
        for i in range(1, len(results)):
            assert results[0] == results[i]

    def test_mixed_atom_types_integration(self):
        """Test with realistic mix of different atom types."""
        mol = Mock(spec=Molecule)
        # Simulate H2SO4-like structure
        # S connected to 4 O, 2 O connected to H
        mol.cn_matrix = np.array([
            [0, 1, 1, 1, 1, 0, 0],  # S (index 0)
            [1, 0, 0, 0, 0, 1, 0],  # O (index 1) -> H
            [1, 0, 0, 0, 0, 0, 1],  # O (index 2) -> H
            [1, 0, 0, 0, 0, 0, 0],  # O (index 3)
            [1, 0, 0, 0, 0, 0, 0],  # O (index 4)
            [0, 1, 0, 0, 0, 0, 0],  # H (index 5)
            [0, 0, 1, 0, 0, 0, 0]   # H (index 6)
        ], dtype=float)
        
        # Covalent radii: S=1.0, O=0.6, H=0.3
        mol.atomic_numbers = np.array([16, 8, 8, 8, 8, 1, 1])
        mol.bond_constraints = []
        
        _define_bond_constraints(mol)
        
        # Should have 6 bonds: 4×S-O + 2×O-H
        assert len(mol.bond_constraints) == 6
        
        # Count bond types
        so_bonds = [c for c in mol.bond_constraints if abs(c["distance"] - (1.02+0.63)) < 1e-10]  # S-O
        oh_bonds = [c for c in mol.bond_constraints if abs(c["distance"] - (0.32+0.63)) < 1e-10]  # O-H
        
        assert len(so_bonds) == 4
        assert len(oh_bonds) == 2

