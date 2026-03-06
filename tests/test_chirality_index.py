"""
Comprehensive test suite for the get_chirality_index function.

This test suite covers:
- Frame independence (rotation/translation invariance)
- Achiral molecules (should return 0)
- Chiral molecules (should return ±1)
- Various molecular topologies and symmetries
- Spherical, symmetric, and asymmetric tops
- Edge cases and robustness
"""

import pytest
import numpy as np
import sys
import os

# Add the molbar directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.chirality.chirality_index import get_chirality_index


def rotation_matrix(axis, angle):
    """Create rotation matrix around axis by angle (radians)."""
    axis = axis / np.linalg.norm(axis)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    ux, uy, uz = axis
    
    R = np.array([
        [cos_a + ux**2*(1-cos_a), ux*uy*(1-cos_a) - uz*sin_a, ux*uz*(1-cos_a) + uy*sin_a],
        [uy*ux*(1-cos_a) + uz*sin_a, cos_a + uy**2*(1-cos_a), uy*uz*(1-cos_a) - ux*sin_a],
        [uz*ux*(1-cos_a) - uy*sin_a, uz*uy*(1-cos_a) + ux*sin_a, cos_a + uz**2*(1-cos_a)]
    ])
    return R


class TestChiralityIndex:
    """Comprehensive test suite for get_chirality_index function."""
    
    def assert_frame_independent(self, coords, weights, expected_magnitude=None, n_trials=10):
        """
        Test that chirality index is frame-independent under rotation and translation.
        
        Args:
            coords: Molecular coordinates
            weights: Atomic weights/priorities
            expected_magnitude: Expected absolute value (if known)
            n_trials: Number of random transformations to test
        """
        coords = np.array(coords, dtype=float)
        weights = np.array(weights, dtype=float)
        
        # Calculate reference chirality
        ref_chirality = get_chirality_index(coords, weights)
        
        # Test multiple random transformations
        for _ in range(n_trials):
            # Random rotation
            axis = np.random.randn(3)
            angle = np.random.uniform(0, 2*np.pi)
            R = rotation_matrix(axis, angle)
            
            # Random translation
            translation = np.random.randn(3) * 10.0
            
            # Apply transformation
            coords_transformed = coords @ R.T + translation
            
            # Calculate chirality after transformation
            transformed_chirality = get_chirality_index(coords_transformed, weights)
            
            # Should be identical (within numerical precision)
            assert abs(transformed_chirality - ref_chirality) < 1e-10, (
                f"Frame dependence detected: {ref_chirality} vs {transformed_chirality}")
        
        # Check expected magnitude if provided
        if expected_magnitude is not None:
            assert abs(abs(ref_chirality) - expected_magnitude) < 1e-10, (
                f"Unexpected magnitude: {abs(ref_chirality)} vs expected {expected_magnitude}")
        
        return ref_chirality
    
    # ===== BASIC FUNCTIONALITY TESTS =====
    
    def test_simple_achiral_molecule(self):
        """Test simple achiral molecule (linear)."""
        coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        weights = np.array([1.0, 1.0, 1.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_simple_chiral_molecule(self):
        """Test simple chiral molecule (tetrahedral with well-separated vertices)."""
        # Create a clearly chiral tetrahedral arrangement
        coords = np.array([
            [0.0, 0.0, 0.0],    # center
            [1.0, 0.0, 0.0],    # along x-axis
            [0.0, 1.0, 0.0],    # along y-axis  
            [0.0, 0.0, 1.0],    # along z-axis
            [0.5, 0.5, 0.5]     # clearly chiral 4th vertex
        ])
        weights = np.array([6.0, 1.0, 8.0, 9.0, 16.0])  # Very different weights for clear chirality
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1  # Should be ±1
    
    # ===== SPHERICAL TOPS =====
    
    def test_perfect_tetrahedron_spherical_top(self):
        """Test perfect tetrahedron (spherical top) - should be achiral."""
        coords = np.array([
            [1, 1, 1],
            [1, -1, -1], 
            [-1, 1, -1],
            [-1, -1, 1]
        ]) / np.sqrt(3)
        weights = np.array([1.0, 1.0, 1.0, 1.0])  # Equal weights
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_octahedron_spherical_top(self):
        """Test octahedron (spherical top) - should be achiral."""
        coords = np.array([
            [1, 0, 0], [-1, 0, 0],   # x-axis
            [0, 1, 0], [0, -1, 0],   # y-axis  
            [0, 0, 1], [0, 0, -1]    # z-axis
        ])
        weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_cube_vertices_spherical_top(self):
        """Test cube vertices (spherical top) - should be achiral."""
        coords = np.array([
            [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
            [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]
        ]) / np.sqrt(3)
        weights = np.ones(8)
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    # ===== SYMMETRIC TOPS =====
    
    def test_prolate_symmetric_top_achiral(self):
        """Test prolate symmetric top (cigar-shaped) - achiral."""
        coords = np.array([
            [0, 0, 0],     # center
            [0, 0, 2],     # top
            [0, 0, -2],    # bottom
            [1, 0, 0],     # ring around center
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0]
        ])
        weights = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_oblate_symmetric_top_achiral(self):
        """Test oblate symmetric top (pancake-shaped) - achiral."""
        coords = np.array([
            [0, 0, 0],     # center
            [2, 0, 0],     # extended in xy-plane
            [-2, 0, 0],
            [0, 2, 0],
            [0, -2, 0],
            [0, 0, 0.5],   # slight z-extension
            [0, 0, -0.5]
        ])
        weights = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_symmetric_top_with_chiral_substitution(self):
        """Test trigonal bipyramidal symmetric top - achiral despite different weights."""
        coords = np.array([
            [0, 0, 0],     # center
            [0, 0, 2],     # top (different weight)
            [0, 0, -2],    # bottom  
            [1, 0, 0],     # ring with different weights
            [-0.5, 0.866, 0],
            [-0.5, -0.866, 0]
        ])
        weights = np.array([1.0, 3.0, 2.0, 4.0, 5.0, 6.0])  # All different
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    # ===== ASYMMETRIC TOPS =====
    
    def test_asymmetric_top_chiral(self):
        """Test asymmetric top - chiral."""
        coords = np.array([
            [0, 0, 0],
            [2, 0, 0],     # different extensions in each direction
            [0, 1.5, 0],
            [0, 0, 1],
            [1, 1, 0.5]
        ])
        weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    def test_asymmetric_top_achiral_by_symmetry(self):
        """Test asymmetric top that's achiral due to symmetry."""
        coords = np.array([
            [0, 0, 0],
            [2, 0, 0], [-2, 0, 0],    # mirror symmetry in yz-plane
            [0, 1.5, 0], [0, -1.5, 0],
            [0, 0, 1], [0, 0, -1]
        ])
        weights = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    # ===== COMPLEX MOLECULAR STRUCTURES =====
    
    def test_chiral_carbon_tetrahedral(self):
        """Test classic chiral carbon center."""
        # Tetrahedral carbon with 4 different substituents
        coords = np.array([
            [0, 0, 0],           # central carbon
            [1, 0, 0],           # substituent 1
            [0, 1, 0],           # substituent 2  
            [0, 0, 1],           # substituent 3
            [-0.5, -0.5, -0.5]   # substituent 4
        ])
        weights = np.array([6.0, 1.0, 8.0, 9.0, 16.0])  # C, H, O, F, S
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    def test_helical_structure_chiral(self):
        """Test helical structure - should be chiral."""
        t = np.linspace(0, 4*np.pi, 20)
        coords = np.column_stack([
            np.cos(t),
            np.sin(t), 
            0.2 * t  # helical pitch
        ])
        weights = np.ones(20)
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    def test_planar_structure_achiral(self):
        """Test planar structure - should be achiral."""
        # Benzene-like ring
        angles = np.linspace(0, 2*np.pi, 7)[:-1]  # 6 atoms
        coords = np.column_stack([
            np.cos(angles),
            np.sin(angles),
            np.zeros(6)  # all in xy-plane
        ])
        weights = np.array([6.0, 6.0, 6.0, 6.0, 6.0, 6.0])  # all carbons
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_propeller_like_chiral(self):
        """Test propeller-like structure - chiral."""
        # Create a more clearly chiral propeller with asymmetric structure
        coords = np.array([
            [0, 0, 0],           # center
            [1, 0, 0],           # first arm
            [0, 1, 0.5],         # second arm (offset upward)
            [0, 0, 1],           # third arm  
            [-1, 0, 0],          # fourth arm
            [0, -1, -0.5],       # fifth arm (offset downward)
            [0.5, 0.5, 0.7]      # asymmetric 6th point
        ])
        weights = np.array([6.0, 1.0, 8.0, 9.0, 16.0, 19.0, 35.0])  # Very different weights
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    def test_chair_conformation_chiral(self):
        """Test chair conformation with substituents - chiral."""
        # Cyclohexane chair with different substituents
        coords = np.array([
            [1.0, 0.0, 0.5],      # axial up
            [0.5, 0.866, -0.25],  # equatorial
            [-0.5, 0.866, 0.5],   # axial up
            [-1.0, 0.0, -0.25],   # equatorial
            [-0.5, -0.866, 0.5],  # axial up
            [0.5, -0.866, -0.25], # equatorial
            # Substituents
            [2.0, 0.0, 1.0],      # large substituent on first carbon
            [1.0, 1.732, -0.5]    # different substituent
        ])
        weights = np.array([6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 16.0, 9.0])
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    def test_spiro_compound_chiral(self):
        """Test spiro compound - can be chiral."""
        coords = np.array([
            [0, 0, 0],         # spiro center
            # First ring
            [1, 0, 0], [1, 1, 0], [0, 1, 0],
            # Second ring (perpendicular)
            [0, 0, 1], [0, 0.5, 1.5], [-0.5, 0, 1],
            # Substituents
            [2, 0, 0],         # on first ring
            [0, 0, 2]          # on second ring
        ])
        weights = np.array([6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 16.0, 9.0])
        
        chirality = self.assert_frame_independent(coords, weights)
        assert abs(chirality) == 1
    
    # ===== EDGE CASES =====
    
    def test_linear_molecule(self):
        """Test linear molecule - should be achiral."""
        coords = np.array([
            [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]
        ])
        weights = np.array([6.0, 6.0, 6.0, 6.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_two_atoms_only(self):
        """Test with only two atoms - should be achiral."""
        coords = np.array([[0, 0, 0], [1, 0, 0]])
        weights = np.array([1.0, 2.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_three_atoms_collinear(self):
        """Test three collinear atoms - should be achiral."""
        coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
        weights = np.array([1.0, 2.0, 3.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_very_small_coordinates(self):
        """Test with very small coordinates."""
        coords = np.array([
            [0, 0, 0],
            [1e-6, 0, 0],
            [0, 1e-6, 0],
            [0, 0, 1e-6],
            [1e-6, 1e-6, 1e-6]
        ]) 
        weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        chirality = self.assert_frame_independent(coords, weights)
        # Should still work with small coordinates
        assert chirality in [-1, 0, 1]
    
    def test_large_coordinates(self):
        """Test with very large coordinates."""
        coords = np.array([
            [0, 0, 0],
            [1e6, 0, 0],
            [0, 1e6, 0], 
            [0, 0, 1e6],
            [1e6, 1e6, 1e6]
        ])
        weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        chirality = self.assert_frame_independent(coords, weights)
        # Should still work with large coordinates
        assert chirality in [-1, 0, 1]
    
    def test_zero_weights(self):
        """Test with some zero weights."""
        coords = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]
        ])
        weights = np.array([1.0, 0.0, 2.0, 3.0])  # One zero weight
        
        chirality = self.assert_frame_independent(coords, weights)
        assert chirality in [-1, 0, 1]
    
    # ===== SYMMETRY TESTS =====
    
    def test_mirror_symmetry_achiral(self):
        """Test molecule with mirror symmetry - should be achiral."""
        coords = np.array([
            [0, 0, 0],           # center
            [1, 0, 1], [-1, 0, 1],    # mirror pair
            [0.5, 1, 0], [-0.5, 1, 0], # mirror pair
            [0, -1, 0]           # on mirror plane
        ])
        weights = np.array([6.0, 8.0, 8.0, 1.0, 1.0, 9.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_inversion_symmetry_achiral(self):
        """Test molecule with inversion symmetry - should be achiral."""
        coords = np.array([
            [0, 0, 0],           # center
            [1, 1, 1], [-1, -1, -1],    # inversion pair
            [1, -1, 0], [-1, 1, 0],     # inversion pair
            [0, 0, 2], [0, 0, -2]       # inversion pair
        ])
        weights = np.array([6.0, 8.0, 8.0, 1.0, 1.0, 9.0, 9.0])
        
        chirality = self.assert_frame_independent(coords, weights, expected_magnitude=0)
        assert chirality == 0
    
    def test_enantiomer_pair(self):
        """Test that enantiomers have opposite chirality."""
        # L-enantiomer
        coords_L = np.array([
            [0, 0, 0],           # center
            [1, 0, 0],           # substituent 1
            [0, 1, 0],           # substituent 2
            [0, 0, 1],           # substituent 3
            [-0.5, -0.5, -0.5]   # substituent 4
        ])
        
        # D-enantiomer (mirror image)
        coords_D = coords_L.copy()
        coords_D[:, 0] *= -1  # reflect through yz-plane
        
        weights = np.array([6.0, 1.0, 8.0, 9.0, 16.0])
        
        chirality_L = self.assert_frame_independent(coords_L, weights)
        chirality_D = self.assert_frame_independent(coords_D, weights)
        
        # Should be opposite signs
        assert chirality_L == -chirality_D
        assert abs(chirality_L) == 1
        assert abs(chirality_D) == 1
    
    # ===== CONSISTENCY TESTS =====
    
    def test_reproducibility(self):
        """Test that same input gives same output."""
        coords = np.array([
            [0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
        ])
        weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        # Calculate multiple times
        results = [get_chirality_index(coords, weights) for _ in range(10)]
        
        # All should be identical
        assert all(r == results[0] for r in results)
    
    def test_input_type_robustness(self):
        """Test different input types (lists, arrays, etc.)."""
        coords_list = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        coords_array = np.array(coords_list)
        
        weights_list = [1.0, 2.0, 3.0, 4.0]
        weights_array = np.array(weights_list)
        
        # Should give same result regardless of input type
        result1 = get_chirality_index(coords_list, weights_list)
        result2 = get_chirality_index(coords_array, weights_array)
        result3 = get_chirality_index(coords_list, weights_array)
        result4 = get_chirality_index(coords_array, weights_list)
        
        assert result1 == result2 == result3 == result4


if __name__ == "__main__":
    pytest.main([__file__])
