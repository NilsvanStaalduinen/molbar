"""
Integration tests for the geometry module with real molecular data.

This module contains tests that verify the geometry classification system works
correctly with realistic molecular structures and coordinates.
"""

import numpy as np
from unittest.mock import Mock
from molbar.geometry.geometry import predict_geometry, _classify_geometries
from molbar.molecule.molecule import Molecule


class TestGeometryIntegration:
    """Integration tests for geometry classification with realistic molecules."""
    
    def test_methane_tetrahedral(self):
        """Test tetrahedral geometry classification for methane."""
        # Realistic methane coordinates (C at origin, H atoms at tetrahedral positions)
        coords = np.array([
            [0.000, 0.000, 0.000],    # Carbon
            [0.629, 0.629, 0.629],    # H1
            [-0.629, -0.629, 0.629],  # H2
            [-0.629, 0.629, -0.629], # H3
            [0.629, -0.629, -0.629]  # H4
        ])
        
        # Normalize to 1.5 Å for consistency with our functions
        normalized_coords = coords.copy()
        for i in range(1, len(coords)):
            direction = coords[i] - coords[0]
            distance = np.linalg.norm(direction)
            if distance > 0:
                normalized_coords[i] = coords[0] + (direction / distance) * 1.5
        
        geometry, probability = predict_geometry(4, normalized_coords)
        
        assert geometry == "tetrahedral"
        assert probability > 0.7
    
    def test_water_bent(self):
        """Test bent geometry classification for water."""
        # Water molecule coordinates (O at origin, H atoms bent)
        coords = np.array([
            [0.000, 0.000, 0.000],   # Oxygen
            [0.757, 0.586, 0.000],   # H1
            [-0.757, 0.586, 0.000]   # H2 (104.5° angle)
        ])
        
        # Normalize to 1.5 Å
        normalized_coords = coords.copy()
        for i in range(1, len(coords)):
            direction = coords[i] - coords[0]
            distance = np.linalg.norm(direction)
            if distance > 0:
                normalized_coords[i] = coords[0] + (direction / distance) * 1.5
        
        geometry, probability = predict_geometry(2, normalized_coords)
        
        assert geometry == "bent"
        assert probability > 0.8
    
    def test_ammonia_trigonal_pyramidal(self):
        """Test trigonal pyramidal geometry for ammonia."""
        # Ammonia coordinates (N at origin, H atoms pyramidal)
        coords = np.array([
            [0.000, 0.000, 0.000],      # Nitrogen
            [0.000, 0.947, -0.383],     # H1
            [0.820, -0.473, -0.383],    # H2
            [-0.820, -0.473, -0.383]    # H3
        ])
        
        # Normalize to 1.5 Å
        normalized_coords = coords.copy()
        for i in range(1, len(coords)):
            direction = coords[i] - coords[0]
            distance = np.linalg.norm(direction)
            if distance > 0:
                normalized_coords[i] = coords[0] + (direction / distance) * 1.5
        
        geometry, probability = predict_geometry(3, normalized_coords)
        
        assert geometry == "trigonal_pyramidal"
        assert probability > 0.6
    
    def test_linear_molecule(self):
        """Test linear geometry for simple diatomic-like arrangement."""
        # Linear arrangement (like CO2 or BeCl2)
        coords = np.array([
            [0.000, 0.000, 0.000],  # Central atom
            [1.500, 0.000, 0.000],  # Atom 1
            [-1.500, 0.000, 0.000] # Atom 2 (180°)
        ])
        
        geometry, probability = predict_geometry(2, coords)
        
        assert geometry == "linear_cn2"
        assert probability > 0.9
    
    def test_coordination_invariance(self):
        """Test that geometry detection is invariant to coordinate translation/rotation."""
        # Original tetrahedral coordinates
        original_coords = np.array([
            [0.000, 0.000, 0.000],
            [1.500, 0.000, 0.000],
            [0.000, 1.500, 0.000],
            [0.000, 0.000, 1.500],
            [0.750, 0.750, 0.750]
        ])
        
        # Translated coordinates
        translation = np.array([5.0, -3.0, 2.0])
        translated_coords = original_coords + translation
        
        # Rotated coordinates (90° around z-axis)
        rotation_matrix = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])
        rotated_coords = np.array([np.dot(rotation_matrix, coord) for coord in original_coords])
        
        # All should give same geometry prediction
        geom_original, _ = predict_geometry(4, original_coords)
        geom_translated, _ = predict_geometry(4, translated_coords)  
        geom_rotated, _ = predict_geometry(4, rotated_coords)
        
        assert geom_original == geom_translated == geom_rotated


class TestClassifyGeometriesIntegration:
    """Integration tests for the full _classify_geometries function."""
    
    def test_molecule_with_multiple_geometries(self):
        """Test molecule containing atoms with different coordination environments."""
        # Create a mock molecule with mixed coordination numbers
        mol = Mock(spec=Molecule)
        mol.n_atoms = 5
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],     # CN=2 (bent)
            [1.5, 0.0, 0.0],     # neighbor of atom 0
            [0.0, 1.0, 0.0],     # neighbor of atom 0  
            [2.0, 2.0, 0.0],     # CN=3 (central)
            [2.5, 2.5, 0.5]      # neighbor of atom 3
        ])
        mol.elements = ["O", "H", "H", "N", "H"]
        mol.atomic_numbers = np.array([8, 1, 1, 7, 1])
        mol.metal_atoms = set()
        mol.ring_atoms = set()
        mol.bo_matrix =  np.zeros((5, 5))
        mol.cn_matrix = np.zeros((5, 5))
        
        # Mock coordination matrix
        cn_matrix = np.array([
            [0.0, 1.0, 1.0, 0.0, 0.0],  # Atom 0: CN=2
            [1.0, 0.0, 0.0, 0.0, 0.0],  # Atom 1: CN=1  
            [1.0, 0.0, 0.0, 0.0, 0.0],  # Atom 2: CN=1
            [0.0, 0.0, 0.0, 0.0, 1.0],  # Atom 3: CN=1
            [0.0, 0.0, 0.0, 1.0, 0.0]   # Atom 4: CN=1
        ])
        
        # Run classification
        _classify_geometries(mol, cn_matrix)
        
        # Check that results are assigned
        assert hasattr(mol, 'geometry_classes')
        assert hasattr(mol, 'geometry_proba')
        assert len(mol.geometry_classes) == 5
        assert len(mol.geometry_proba) == 5


class TestGeometryPerformance:
    """Performance tests for geometry classification."""
    
    def test_large_molecule_performance(self):
        """Test that geometry classification scales reasonably with molecule size."""
        import time
        
        # Create a large mock molecule
        n_atoms = 100
        mol = Mock(spec=Molecule)
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.random((n_atoms, 3)) * 10  # Random coordinates
        mol.elements = ["C"] * n_atoms
        mol.metal_atoms = set()
        mol.ring_atoms = set()
        mol.atomic_numbers = np.array([6] * n_atoms)
        mol.bo_matrix = np.zeros((n_atoms, n_atoms))
        mol.cn_matrix = np.zeros((n_atoms, n_atoms))
        # Random sparse coordination matrix (most atoms have CN=1-4)
        cn_matrix = np.random.random((n_atoms, n_atoms)) * 0.1
        cn_matrix = (cn_matrix + cn_matrix.T) / 2  # Make symmetric
        np.fill_diagonal(cn_matrix, 0)  # No self-connections
        
        # Time the classification
        start_time = time.time()
        _classify_geometries(mol, cn_matrix)
        end_time = time.time()
        
        # Should complete in reasonable time (< 5 seconds for 100 atoms)
        assert (end_time - start_time) < 5.0
        
        # Check results
        assert len(mol.geometry_classes) == n_atoms
        assert len(mol.geometry_proba) == n_atoms


class TestEdgeCaseIntegration:
    """Integration tests for edge cases and error conditions."""
    
    def test_degenerate_molecular_arrangements(self):
        """Test handling of degenerate coordinate arrangements."""
        # All atoms at same position (degenerate)
        coords_degenerate = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ])
        
        # Should handle gracefully without crashing
        geometry, probability = predict_geometry(2, coords_degenerate)
        
        # Should return some valid geometry class and probability
        assert isinstance(geometry, str)
        assert 0.0 <= probability <= 1.0
    
    def test_very_small_distances(self):
        """Test handling of very small interatomic distances."""
        coords_small = np.array([
            [0.000, 0.000, 0.000],
            [0.001, 0.000, 0.000],  # Very small distance
            [0.000, 0.001, 0.000]   # Very small distance
        ])
        
        # Should handle without numerical issues
        geometry, probability = predict_geometry(2, coords_small)
        
        assert isinstance(geometry, str)
        assert 0.0 <= probability <= 1.0
    
    def test_very_large_distances(self):
        """Test handling of very large interatomic distances."""
        coords_large = np.array([
            [0.0, 0.0, 0.0],
            [1000.0, 0.0, 0.0],      # Very large distance
            [0.0, 1000.0, 0.0]       # Very large distance
        ])
        
        # Should normalize properly and handle without issues
        geometry, probability = predict_geometry(2, coords_large)
        
        assert isinstance(geometry, str)
        assert 0.0 <= probability <= 1.0
