"""
Integration tests for the enhanced Molecule class.

This module contains integration tests that verify the Molecule class works
correctly with real molecular structure files and in combination with other
parts of the MolBar system.
"""

import pytest
import numpy as np
import tempfile
import os

from molbar.molecule.molecule import Molecule, InvalidMoleculeError, FileLoadError


class TestMoleculeFileIntegration:
    """Integration tests for file loading with various formats."""
    
    def create_xyz_file(self, atoms_data, comment="Test molecule"):
        """Helper to create XYZ file with given atom data."""
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write(f"{len(atoms_data)}\n{comment}\n")
        for element, x, y, z in atoms_data:
            temp_file.write(f"{element:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        temp_file.close()
        return temp_file.name
    
    def test_water_molecule_integration(self):
        """Test loading and analyzing a water molecule."""
        atoms_data = [
            ('O', 0.000000, 0.000000, 0.117499),
            ('H', 0.000000, 0.757200, -0.469996),
            ('H', 0.000000, -0.757200, -0.469996)
        ]
        filepath = self.create_xyz_file(atoms_data, "Water molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Basic properties
            assert mol.n_atoms == 3
            assert mol.get_formula() == "H2O"
            
            # Check elements are correct
            expected_elements = ['O', 'H', 'H']
            assert list(mol.elements) == expected_elements
            
            # Check coordinates are loaded correctly
            assert mol.coordinates.shape == (3, 3)
            assert np.isclose(mol.coordinates[0, 2], 0.117499, atol=1e-6)
            
            # Check atomic properties
            assert mol.atomic_numbers[0] == 8  # Oxygen
            assert mol.atomic_numbers[1] == 1  # Hydrogen
            assert mol.atomic_numbers[2] == 1  # Hydrogen
            
            # Check molecular mass (approximately 18 amu for water)
            total_mass = mol.get_total_mass()
            assert 17.5 < total_mass < 18.5
            
            # String representations
            assert "H2O" in str(mol)
            assert "H2O" in repr(mol)
            
        finally:
            os.unlink(filepath)
    
    def test_methane_molecule_integration(self):
        """Test loading and analyzing a methane molecule."""
        atoms_data = [
            ('C', 0.000000, 0.000000, 0.000000),
            ('H', 0.629118, 0.629118, 0.629118),
            ('H', -0.629118, -0.629118, 0.629118),
            ('H', -0.629118, 0.629118, -0.629118),
            ('H', 0.629118, -0.629118, -0.629118)
        ]
        filepath = self.create_xyz_file(atoms_data, "Methane molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Basic properties
            assert mol.n_atoms == 5
            assert mol.get_formula() == "CH4"
            
            # Check elements
            assert mol.elements[0] == 'C'
            assert all(mol.elements[i] == 'H' for i in range(1, 5))
            
            # Check symmetry - center of mass should be at origin
            com = mol.get_center_of_mass()
            assert all(abs(coord) < 1e-10 for coord in com)
            
            # Check molecular mass (approximately 16 amu for methane)
            total_mass = mol.get_total_mass()
            assert 15.5 < total_mass < 16.5
            
        finally:
            os.unlink(filepath)
    
    def test_benzene_molecule_integration(self):
        """Test loading and analyzing a benzene molecule."""
        atoms_data = [
            ('C', 1.400000, 0.000000, 0.000000),
            ('C', 0.700000, 1.212436, 0.000000),
            ('C', -0.700000, 1.212436, 0.000000),
            ('C', -1.400000, 0.000000, 0.000000),
            ('C', -0.700000, -1.212436, 0.000000),
            ('C', 0.700000, -1.212436, 0.000000),
            ('H', 2.488442, 0.000000, 0.000000),
            ('H', 1.244221, 2.155468, 0.000000),
            ('H', -1.244221, 2.155468, 0.000000),
            ('H', -2.488442, 0.000000, 0.000000),
            ('H', -1.244221, -2.155468, 0.000000),
            ('H', 1.244221, -2.155468, 0.000000)
        ]
        filepath = self.create_xyz_file(atoms_data, "Benzene molecule")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Basic properties
            assert mol.n_atoms == 12
            assert mol.get_formula() == "C6H6"
            
            # Check elements
            carbon_count = sum(1 for elem in mol.elements if elem == 'C')
            hydrogen_count = sum(1 for elem in mol.elements if elem == 'H')
            assert carbon_count == 6
            assert hydrogen_count == 6
            
            # Check molecular mass (approximately 78 amu for benzene)
            total_mass = mol.get_total_mass()
            assert 77 < total_mass < 79
            
        finally:
            os.unlink(filepath)
    
    def test_metal_complex_integration(self):
        """Test loading a molecule with metal atoms."""
        atoms_data = [
            ('Fe', 0.000000, 0.000000, 0.000000),
            ('N', 2.000000, 0.000000, 0.000000),
            ('N', -2.000000, 0.000000, 0.000000),
            ('N', 0.000000, 2.000000, 0.000000),
            ('N', 0.000000, -2.000000, 0.000000),
            ('N', 0.000000, 0.000000, 2.000000),
            ('N', 0.000000, 0.000000, -2.000000)
        ]
        filepath = self.create_xyz_file(atoms_data, "Iron complex")
        
        try:
            mol = Molecule(filepath=filepath)
            
            # Basic properties
            assert mol.n_atoms == 7
            assert mol.get_formula() == "FeN6"
            
            # Check metal detection
            assert len(mol.metal_atoms) == 1
            assert mol.metal_atoms[0] == 0  # First atom (Fe)
            assert mol.is_metal[0] == 1
            assert all(mol.is_metal[i] == 0 for i in range(1, 7))  # N atoms not metal
            
            # Check metal matrix
            assert mol.is_metal_matrix[0, 0] == 1  # Fe-Fe
            assert mol.is_metal_matrix[0, 1] == 1  # Fe-N
            assert mol.is_metal_matrix[1, 0] == 1  # N-Fe
            assert mol.is_metal_matrix[1, 1] == 0  # N-N
            
        finally:
            os.unlink(filepath)


class TestMoleculeDirectInputIntegration:
    """Integration tests for direct coordinate/element input."""
    
    def test_amino_acid_integration(self):
        """Test creating an amino acid (glycine) from coordinates."""
        # Glycine coordinates (simplified)
        coordinates = [
            [0.000, 0.000, 0.000],   # N
            [1.458, 0.000, 0.000],   # C (alpha)
            [2.009, 1.325, 0.000],   # C (carboxyl)
            [3.218, 1.525, 0.000],   # O (carboxyl)
            [1.200, 2.200, 0.000],   # O (hydroxyl)
            [1.821, -0.544, 0.890],  # H (alpha)
            [1.821, -0.544, -0.890], # H (alpha)
            [-0.333, 0.000, 0.890],  # H (amino)
            [-0.333, 0.000, -0.890], # H (amino)
            [0.600, 3.000, 0.000]    # H (hydroxyl)
        ]
        elements = ['N', 'C', 'C', 'O', 'O', 'H', 'H', 'H', 'H', 'H']
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Basic properties
        assert mol.n_atoms == 10
        assert mol.get_formula() == "C2H5NO2"
        
        # Check atomic composition
        element_counts = {}
        for elem in mol.elements:
            element_counts[elem] = element_counts.get(elem, 0) + 1
        
        assert element_counts['C'] == 2
        assert element_counts['H'] == 5
        assert element_counts['N'] == 1
        assert element_counts['O'] == 2
        
        # Check molecular mass (glycine ~ 75 amu)
        total_mass = mol.get_total_mass()
        assert 70 < total_mass < 80
    
    def test_charged_molecule_integration(self):
        """Test creating a charged molecule."""
        # Ammonium ion (NH4+)
        coordinates = [
            [0.000, 0.000, 0.000],   # N
            [0.629, 0.629, 0.629],   # H
            [-0.629, -0.629, 0.629], # H
            [-0.629, 0.629, -0.629], # H
            [0.629, -0.629, -0.629]  # H
        ]
        elements = ['N', 'H', 'H', 'H', 'H']
        charge = 1
        
        mol = Molecule(coordinates=coordinates, elements=elements, total_charge=charge)
        
        # Basic properties
        assert mol.n_atoms == 5
        assert mol.get_formula() == "H4N"
        assert mol.total_charge == 1
        
        # Check string representation includes charge
        assert "charge=1" in repr(mol)
    
    def test_large_molecule_integration(self):
        """Test creating a larger molecule to verify scalability."""
        # Create a linear alkane chain (decane: C10H22)
        coordinates = []
        elements = []
        
        # Carbon backbone
        for i in range(10):
            coordinates.append([i * 1.5, 0.0, 0.0])
            elements.append('C')
        
        # Add hydrogens (simplified - just end methyl groups)
        # First carbon: 3 H atoms
        coordinates.extend([
            [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [-0.5, 0.0, -0.5]
        ])
        elements.extend(['H', 'H', 'H'])
        
        # Last carbon: 3 H atoms
        coordinates.extend([
            [14.0, 0.5, 0.5], [14.0, -0.5, 0.5], [14.0, 0.0, -0.5]
        ])
        elements.extend(['H', 'H', 'H'])
        
        # Middle carbons: 2 H atoms each (simplified)
        for i in range(1, 9):
            x = i * 1.5
            coordinates.extend([[x, 1.0, 0.0], [x, -1.0, 0.0]])
            elements.extend(['H', 'H'])
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        # Basic properties
        assert mol.n_atoms == 32  # 10 C + 22 H
        
        # Check carbon count
        carbon_count = sum(1 for elem in mol.elements if elem == 'C')
        hydrogen_count = sum(1 for elem in mol.elements if elem == 'H')
        assert carbon_count == 10
        assert hydrogen_count == 22
        
        # Check all atomic properties arrays have correct length
        assert len(mol.atomic_numbers) == 32
        assert len(mol.masses) == 32
        assert len(mol.is_metal) == 32
        assert mol.rigidity_matrix.shape == (32, 32)
        assert mol.bo_matrix.shape == (32, 32)


class TestMoleculePropertyIntegration:
    """Integration tests for molecular property calculations."""
    
    def test_center_of_mass_accuracy(self):
        """Test center of mass calculation accuracy."""
        # Create a symmetric molecule (square planar)
        coordinates = [
            [1.0, 1.0, 0.0],   # Corner 1
            [-1.0, 1.0, 0.0],  # Corner 2
            [-1.0, -1.0, 0.0], # Corner 3
            [1.0, -1.0, 0.0]   # Corner 4
        ]
        elements = ['C', 'C', 'C', 'C']  # Same mass atoms
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        com = mol.get_center_of_mass()
        
        # Should be at origin for symmetric molecule
        assert abs(com[0]) < 1e-10
        assert abs(com[1]) < 1e-10
        assert abs(com[2]) < 1e-10
    
    def test_mass_weighted_center_of_mass(self):
        """Test center of mass with different atomic masses."""
        # Heavy atom at one end, light atom at other
        coordinates = [
            [0.0, 0.0, 0.0],   # Heavy atom (e.g., Pb)
            [10.0, 0.0, 0.0]   # Light atom (e.g., H)
        ]
        elements = ['Pb', 'H']  # Lead and Hydrogen
        
        mol = Molecule(coordinates=coordinates, elements=elements)
        com = mol.get_center_of_mass()
        
        # Center of mass should be closer to heavy atom
        assert com[0] < 5.0  # Should be less than midpoint
        assert com[0] > 0.0  # But still positive
    
    def test_formula_ordering_consistency(self):
        """Test that molecular formula ordering is consistent."""
        # Same atoms, different order
        coordinates1 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        elements1 = ['H', 'C', 'O']
        
        coordinates2 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        elements2 = ['O', 'H', 'C']
        
        mol1 = Molecule(coordinates=coordinates1, elements=elements1)
        mol2 = Molecule(coordinates=coordinates2, elements=elements2)
        
        # Formula should be the same regardless of atom order
        assert mol1.get_formula() == mol2.get_formula()
        assert mol1.get_formula() == "CHO"


class TestMoleculeErrorIntegration:
    """Integration tests for error handling in realistic scenarios."""
    
    def test_corrupted_file_handling(self):
        """Test handling of corrupted molecular structure files."""
        # Create file with invalid format
        temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.xyz', delete=False)
        temp_file.write("This is not a valid XYZ file\nRandom text\n")
        temp_file.close()
        
        try:
            with pytest.raises(FileLoadError):
                Molecule(filepath=temp_file.name)
        finally:
            os.unlink(temp_file.name)
    
    def test_mixed_valid_invalid_elements(self):
        """Test handling of mixed valid and invalid elements."""
        coordinates = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        elements = ['C', 'Zz']  # Valid and invalid element
        
        with pytest.raises(InvalidMoleculeError, match="Invalid elements found"):
            Molecule(coordinates=coordinates, elements=elements)
    
    def test_extreme_coordinates(self):
        """Test handling of extreme coordinate values."""
        coordinates = [[1e10, 1e10, 1e10]]  # Very large coordinates
        elements = ['C']
        
        # Should not raise error for large but finite values
        mol = Molecule(coordinates=coordinates, elements=elements)
        assert mol.n_atoms == 1
        
        # But should raise error for infinite values
        coordinates_inf = [[float('inf'), 0.0, 0.0]]
        with pytest.raises(InvalidMoleculeError, match="Coordinates contain NaN or infinite values"):
            Molecule(coordinates=coordinates_inf, elements=elements)


class TestMoleculePerformanceIntegration:
    """Integration tests for performance with larger molecules."""
    
    def test_medium_size_molecule_performance(self):
        """Test performance with medium-sized molecules."""
        # Create a protein-like molecule (simplified)
        n_atoms = 1000
        coordinates = np.random.rand(n_atoms, 3) * 20  # Random coordinates in 20x20x20 box
        elements = ['C'] * 500 + ['N'] * 200 + ['O'] * 200 + ['H'] * 100
        
        # Should create without significant delay
        mol = Molecule(coordinates=coordinates, elements=elements)
        
        assert mol.n_atoms == n_atoms
        assert len(mol.atomic_numbers) == n_atoms
        assert mol.rigidity_matrix.shape == (n_atoms, n_atoms)
        
        # Basic calculations should work
        formula = mol.get_formula()
        assert 'C500' in formula
        assert 'H100' in formula
        assert 'N200' in formula
        assert 'O200' in formula
        
        total_mass = mol.get_total_mass()
        assert total_mass > 0
        
        com = mol.get_center_of_mass()
        assert len(com) == 3


@pytest.fixture
def example_molecules():
    """Fixture providing various example molecules for testing."""
    molecules = {}
    
    # Water
    molecules['water'] = Molecule(
        coordinates=[[0.0, 0.0, 0.117], [0.0, 0.757, -0.470], [0.0, -0.757, -0.470]],
        elements=['O', 'H', 'H']
    )
    
    # Methane
    molecules['methane'] = Molecule(
        coordinates=[
            [0.0, 0.0, 0.0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
            [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629]
        ],
        elements=['C', 'H', 'H', 'H', 'H']
    )
    
    # Ammonia
    molecules['ammonia'] = Molecule(
        coordinates=[
            [0.0, 0.0, 0.0], [0.0, -0.816, -0.577], [0.707, 0.408, -0.577], [-0.707, 0.408, -0.577]
        ],
        elements=['N', 'H', 'H', 'H']
    )
    
    return molecules


class TestMoleculeSystemIntegration:
    """System-level integration tests using multiple example molecules."""
    
    def test_multiple_molecules_consistency(self, example_molecules):
        """Test that multiple molecules behave consistently."""
        for name, mol in example_molecules.items():
            # All molecules should have basic properties
            assert mol.n_atoms > 0
            assert len(mol.elements) == mol.n_atoms
            assert mol.coordinates.shape == (mol.n_atoms, 3)
            
            # All should have valid formulas
            formula = mol.get_formula()
            assert isinstance(formula, str)
            assert len(formula) > 0
            
            # All should have positive masses
            mass = mol.get_total_mass()
            assert mass > 0
            
            # All should have valid center of mass
            com = mol.get_center_of_mass()
            assert len(com) == 3
            assert all(np.isfinite(com))
    
    def test_molecule_comparison(self, example_molecules):
        """Test comparing properties between different molecules."""
        water = example_molecules['water']
        methane = example_molecules['methane']
        ammonia = example_molecules['ammonia']
        
        # Different formulas
        assert water.get_formula() != methane.get_formula()
        assert water.get_formula() != ammonia.get_formula()
        assert methane.get_formula() != ammonia.get_formula()
        
        # Different atom counts
        assert water.n_atoms == 3
        assert methane.n_atoms == 5
        assert ammonia.n_atoms == 4
        
        # Different masses
        water_mass = water.get_total_mass()
        methane_mass = methane.get_total_mass()
        ammonia_mass = ammonia.get_total_mass()
        
        assert water_mass != methane_mass
        assert water_mass != ammonia_mass
        assert methane_mass != ammonia_mass
