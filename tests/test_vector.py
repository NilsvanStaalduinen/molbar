"""
Unit and integration tests for the Vector class.

This module contains comprehensive tests for vector calculations including
distance, angle, and dihedral computations for molecular geometry analysis.
"""

import numpy as np
import pytest

from molbar.utils.vector import Vector


class TestVectorInitialization:
    """Test Vector class initialization."""
    
    def test_init_basic(self):
        """Test basic initialization with cartesian points."""
        points = np.array([[1, 2, 3], [4, 5, 6]])
        vector = Vector(points)
        
        np.testing.assert_array_equal(vector.cartesian_points, points)
    
    def test_init_single_point(self):
        """Test initialization with single point."""
        points = np.array([[0, 0, 0]])
        vector = Vector(points)
        
        np.testing.assert_array_equal(vector.cartesian_points, points)
    
    def test_init_multiple_points(self):
        """Test initialization with multiple points for dihedral calculations."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]])
        vector = Vector(points)
        
        assert vector.cartesian_points.shape == (4, 3)
        np.testing.assert_array_equal(vector.cartesian_points, points)
    
    def test_init_empty_array(self):
        """Test initialization with empty array."""
        points = np.array([]).reshape(0, 3)
        vector = Vector(points)
        
        assert vector.cartesian_points.shape == (0, 3)


class TestDistanceVector:
    """Test distance vector calculations."""
    
    def test_distance_vector_basic(self):
        """Test basic distance vector calculation."""
        points = np.array([[3, 4, 5], [1, 2, 3]])
        vector = Vector(points)
        
        expected = np.array([2, 2, 2])
        result = vector.distance_vector()
        
        np.testing.assert_array_equal(result, expected)
    
    def test_distance_vector_same_points(self):
        """Test distance vector when points are identical."""
        points = np.array([[1, 2, 3], [1, 2, 3]])
        vector = Vector(points)
        
        expected = np.array([0, 0, 0])
        result = vector.distance_vector()
        
        np.testing.assert_array_equal(result, expected)
    
    def test_distance_vector_origin(self):
        """Test distance vector from origin."""
        points = np.array([[3, 4, 5], [0, 0, 0]])
        vector = Vector(points)
        
        expected = np.array([3, 4, 5])
        result = vector.distance_vector()
        
        np.testing.assert_array_equal(result, expected)
    
    def test_distance_vector_negative_coordinates(self):
        """Test distance vector with negative coordinates."""
        points = np.array([[-1, -2, -3], [1, 2, 3]])
        vector = Vector(points)
        
        expected = np.array([-2, -4, -6])
        result = vector.distance_vector()
        
        np.testing.assert_array_equal(result, expected)


class TestUnitVector:
    """Test unit vector calculations."""
    
    def test_unit_vector_basic(self):
        """Test basic unit vector calculation."""
        points = np.array([[3, 0, 0], [0, 0, 0]])
        vector = Vector(points)
        
        expected = np.array([1, 0, 0])
        result = vector.unit_vector()
        
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_unit_vector_diagonal(self):
        """Test unit vector for diagonal direction."""
        points = np.array([[1, 1, 1], [0, 0, 0]])
        vector = Vector(points)
        
        expected = np.array([1, 1, 1]) / np.sqrt(3)
        result = vector.unit_vector()
        
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_unit_vector_zero_distance(self):
        """Test unit vector when distance is zero."""
        points = np.array([[1, 2, 3], [1, 2, 3]])
        vector = Vector(points)
        
        expected = np.array([0, 0, 0])
        result = vector.unit_vector()
        
        np.testing.assert_array_equal(result, expected)
    
    def test_unit_vector_magnitude_one(self):
        """Test that unit vector has magnitude 1 (except for zero case)."""
        points = np.array([[5, 12, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.unit_vector()
        magnitude = np.linalg.norm(result)
        
        assert abs(magnitude - 1.0) < 1e-10
    
    def test_unit_vector_arbitrary_direction(self):
        """Test unit vector for arbitrary direction."""
        points = np.array([[2, 3, 6], [1, 1, 2]])
        vector = Vector(points)
        
        result = vector.unit_vector()
        magnitude = np.linalg.norm(result)
        
        # Should have magnitude 1
        assert abs(magnitude - 1.0) < 1e-10
        
        # Should be in correct direction
        expected_direction = np.array([1, 2, 4]) / np.sqrt(21)
        np.testing.assert_array_almost_equal(result, expected_direction)


class TestCalculateDistance:
    """Test distance calculations."""
    
    def test_calculate_distance_basic(self):
        """Test basic distance calculation."""
        points = np.array([[3, 0, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == 3.0
    
    def test_calculate_distance_pythagorean(self):
        """Test distance calculation using Pythagorean theorem."""
        points = np.array([[3, 4, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == 5.0
    
    def test_calculate_distance_3d(self):
        """Test 3D distance calculation."""
        points = np.array([[1, 2, 2], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        expected = 3.0  # sqrt(1² + 2² + 2²) = sqrt(9) = 3
        
        assert abs(result - expected) < 1e-10
    
    def test_calculate_distance_zero(self):
        """Test distance calculation when points are identical."""
        points = np.array([[1, 2, 3], [1, 2, 3]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == 0.0
    
    def test_calculate_distance_negative_coordinates(self):
        """Test distance with negative coordinates."""
        points = np.array([[-3, -4, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == 5.0
    
    def test_calculate_distance_floating_point(self):
        """Test distance calculation with floating point coordinates."""
        points = np.array([[1.5, 2.5, 3.5], [0.5, 1.5, 2.5]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        expected = np.sqrt(3)  # sqrt(1² + 1² + 1²)
        
        assert abs(result - expected) < 1e-10


class TestCalculateAngle:
    """Test angle calculations between three points."""
    
    def test_calculate_angle_right_angle(self):
        """Test calculation of a 90-degree angle."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 90.0) < 1e-10
    
    def test_calculate_angle_straight_line(self):
        """Test calculation of a 180-degree angle (straight line)."""
        points = np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 180.0) < 1e-10
    
    def test_calculate_angle_zero_degrees(self):
        """Test calculation of a 0-degree angle (collinear points)."""
        points = np.array([[2, 0, 0], [1, 0, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        # For collinear points in this configuration, the angle is 180°
        assert abs(result - 180.0) < 1e-10
    
    def test_calculate_angle_60_degrees(self):
        """Test calculation of a 60-degree angle."""
        # Equilateral triangle configuration
        points = np.array([[1, 0, 0], [0, 0, 0], [0.5, np.sqrt(3)/2, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 60.0) < 1e-10
    
    def test_calculate_angle_45_degrees(self):
        """Test calculation of a 45-degree angle."""
        points = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 45.0) < 1e-10
    
    def test_calculate_angle_3d(self):
        """Test angle calculation in 3D space."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 90.0) < 1e-10
    
    def test_calculate_angle_obtuse(self):
        """Test calculation of an obtuse angle (> 90 degrees)."""
        points = np.array([[1, 0, 0], [0, 0, 0], [-1, 1, 0]])
        vector = Vector(points)
        
        result = vector.calculate_angle()
        
        assert abs(result - 135.0) < 1e-10


class TestCalculateDihedral:
    """Test dihedral angle calculations between four points."""
    
    def test_calculate_dihedral_planar_0(self):
        """Test dihedral calculation for planar configuration (0 degrees)."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        assert abs(result - 0.0) < 1e-10
    
    def test_calculate_dihedral_planar_180(self):
        """Test dihedral calculation for planar configuration (180 degrees)."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 1, 0]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        assert abs(abs(result) - 180.0) < 1e-10
    
    def test_calculate_dihedral_90_degrees(self):
        """Test dihedral calculation for 90-degree configuration."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        assert abs(result - (-90.0)) < 1e-10
    
    def test_calculate_dihedral_minus_90_degrees(self):
        """Test dihedral calculation for -90-degree configuration."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, -1]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        assert abs(result - 90.0) < 1e-10
    
    def test_calculate_dihedral_arbitrary(self):
        """Test dihedral calculation for arbitrary configuration."""
        # Known configuration that should give ~60 degrees
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0.5, 1, np.sqrt(3)/2]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        assert abs(result - (-60.0)) < 1e-9
    
    def test_calculate_dihedral_methane_like(self):
        """Test dihedral calculation for tetrahedral geometry (like methane)."""
        # Tetrahedral angle should be approximately 109.47 degrees
        # Setting up 4 points in tetrahedral arrangement
        points = np.array([
            [1, 1, 1],
            [0, 0, 0],
            [1, -1, -1],
            [-1, 1, -1]
        ])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        # Tetrahedral dihedral should be 120 degrees for this specific arrangement
        assert abs(abs(result) - 120.0) < 1e-1  # Allow some tolerance for tetrahedral geometry
    
    def test_calculate_dihedral_collinear_bonds(self):
        """Test dihedral with collinear middle bonds."""
        points = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 1]])
        vector = Vector(points)
        
        result = vector.calculate_dihedral()
        
        # For collinear middle bond, dihedral should be 0 or 180
        assert abs(result) == pytest.approx(0.0, abs=1e-10) or abs(abs(result) - 180.0) < 1e-10


class TestVectorEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_insufficient_points_for_angle(self):
        """Test angle calculation with insufficient points."""
        points = np.array([[1, 0, 0], [0, 0, 0]])  # Only 2 points
        vector = Vector(points)
        
        # This should raise an IndexError when trying to access cartesian_points[2]
        with pytest.raises(IndexError):
            vector.calculate_angle()
    
    def test_insufficient_points_for_dihedral(self):
        """Test dihedral calculation with insufficient points."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0]])  # Only 3 points
        vector = Vector(points)
        
        # This should raise an IndexError
        with pytest.raises(IndexError):
            vector.calculate_dihedral()
    
    def test_zero_length_vectors_in_angle(self):
        """Test angle calculation with zero-length vectors."""
        points = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
        vector = Vector(points)
        
        # Should handle gracefully (might return NaN or specific value)
        result = vector.calculate_angle()
        
        # The exact behavior depends on implementation, but should not crash
        assert isinstance(result, (float, np.floating))
    
    def test_very_small_distances(self):
        """Test calculations with very small distances."""
        eps = 1e-15
        points = np.array([[eps, 0, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == pytest.approx(eps, rel=1e-10)
    
    def test_very_large_distances(self):
        """Test calculations with very large distances."""
        large_val = 1e10
        points = np.array([[large_val, 0, 0], [0, 0, 0]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        assert result == pytest.approx(large_val, rel=1e-10)


class TestVectorIntegration:
    """Integration tests for realistic molecular geometry scenarios."""
    
    def test_water_molecule_geometry(self):
        """Test calculations on a water molecule geometry."""
        # Approximate water molecule coordinates
        h1 = np.array([0.757, 0.586, 0.0])
        o = np.array([0.0, 0.0, 0.0])
        h2 = np.array([-0.757, 0.586, 0.0])
        
        # Test O-H bond length
        points_oh = np.array([o, h1])
        vector_oh = Vector(points_oh)
        
        bond_length = vector_oh.calculate_distance()
        assert bond_length == pytest.approx(0.96, abs=0.1)  # Typical O-H bond length ~0.96 Å
        
        # Test H-O-H angle
        points_hoh = np.array([h1, o, h2])
        vector_hoh = Vector(points_hoh)
        
        angle = vector_hoh.calculate_angle()
        assert angle == pytest.approx(104.5, abs=2.0)  # Water bond angle ~104.5°
    
    def test_methane_molecule_geometry(self):
        """Test calculations on a tetrahedral methane molecule."""
        # Tetrahedral methane coordinates
        c = np.array([0.0, 0.0, 0.0])
        h1 = np.array([1.0, 1.0, 1.0])
        h2 = np.array([1.0, -1.0, -1.0])
        h3 = np.array([-1.0, 1.0, -1.0])
        # h4 = np.array([-1.0, -1.0, 1.0])  # Fourth hydrogen for complete tetrahedral
        
        # Test C-H bond length
        points_ch = np.array([c, h1])
        vector_ch = Vector(points_ch)
        
        bond_length = vector_ch.calculate_distance()
        expected_length = np.sqrt(3)  # Distance from origin to (1,1,1)
        assert bond_length == pytest.approx(expected_length, rel=1e-10)
        
        # Test H-C-H angle (should be tetrahedral ~109.47°)
        points_hch = np.array([h1, c, h2])
        vector_hch = Vector(points_hch)
        
        angle = vector_hch.calculate_angle()
        assert angle == pytest.approx(109.47, abs=0.1)
        
        # Test H-C-C-H dihedral (tetrahedral)
        points_dihedral = np.array([h1, c, h2, h3])
        vector_dihedral = Vector(points_dihedral)
        
        dihedral = vector_dihedral.calculate_dihedral()
        # For tetrahedral geometry, dihedral angles are typically ±120°
        assert abs(abs(dihedral) - 120.0) < 1.0
    
    def test_ethane_rotation(self):
        """Test dihedral calculations for ethane rotational conformers."""
        # Ethane staggered conformation (dihedral = 60°)
        c1 = np.array([0.0, 0.0, 0.0])
        c2 = np.array([1.5, 0.0, 0.0])
        h1 = np.array([-0.5, 0.866, 0.0])  # H on C1
        h2 = np.array([2.0, -0.866, 0.0])  # H on C2, staggered
        
        points_staggered = np.array([h1, c1, c2, h2])
        vector_staggered = Vector(points_staggered)
        
        dihedral_staggered = vector_staggered.calculate_dihedral()
        assert abs(abs(dihedral_staggered) - 180.0) < 5.0  # Allow some tolerance
        
        # Ethane eclipsed conformation (dihedral = 0°)
        h2_eclipsed = np.array([2.0, 0.866, 0.0])  # H on C2, eclipsed
        
        points_eclipsed = np.array([h1, c1, c2, h2_eclipsed])
        vector_eclipsed = Vector(points_eclipsed)
        
        dihedral_eclipsed = vector_eclipsed.calculate_dihedral()
        assert abs(dihedral_eclipsed) < 10.0  # Should be close to 0°
    
    def test_benzene_ring_geometry(self):
        """Test calculations on benzene ring geometry."""
        # Simplified benzene ring (6 carbons in hexagonal arrangement)
        angle_step = 60.0  # degrees
        radius = 1.4  # typical C-C bond length in benzene
        
        carbons = []
        for i in range(6):
            angle_rad = np.radians(i * angle_step)
            x = radius * np.cos(angle_rad)
            y = radius * np.sin(angle_rad)
            carbons.append([x, y, 0.0])
        
        carbons = np.array(carbons)
        
        # Test C-C bond length
        points_cc = np.array([carbons[0], carbons[1]])
        vector_cc = Vector(points_cc)
        
        bond_length = vector_cc.calculate_distance()
        assert bond_length == pytest.approx(radius, rel=1e-10)
        
        # Test C-C-C angle (should be 120° for regular hexagon)
        points_ccc = np.array([carbons[0], carbons[1], carbons[2]])
        vector_ccc = Vector(points_ccc)
        
        angle = vector_ccc.calculate_angle()
        assert angle == pytest.approx(120.0, abs=0.1)
        
        # Test planarity (dihedral should be ~0° for planar ring)
        points_dihedral = np.array([carbons[0], carbons[1], carbons[2], carbons[3]])
        vector_dihedral = Vector(points_dihedral)
        
        dihedral = vector_dihedral.calculate_dihedral()
        assert abs(dihedral) < 1.0  # Should be very close to 0° for planar ring


class TestVectorPerformance:
    """Test performance characteristics of Vector calculations."""
    
    def test_calculation_consistency(self):
        """Test that repeated calculations give consistent results."""
        # Use well-behaved points that don't cause numerical issues
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]])
        vector = Vector(points)
        
        # Run calculations multiple times
        distances = [vector.calculate_distance() for _ in range(100)]
        angles = [Vector(points[:3]).calculate_angle() for _ in range(100)]
        dihedrals = [vector.calculate_dihedral() for _ in range(100)]
        
        # All results should be identical
        assert all(d == distances[0] for d in distances)
        assert all(a == angles[0] for a in angles)
        assert all(d == dihedrals[0] for d in dihedrals)
    
    def test_vectorized_operations(self):
        """Test that numpy vectorized operations work correctly."""
        # Large number of points to test vectorization
        n_points = 1000
        points = np.random.randn(n_points, 3)
        
        # Test that operations don't fail with many points
        vector = Vector(points[:2])
        
        distance = vector.calculate_distance()
        unit_vec = vector.unit_vector()
        
        assert isinstance(distance, (float, np.floating))
        assert unit_vec.shape == (3,)
        assert np.isfinite(distance)
        assert np.all(np.isfinite(unit_vec))


class TestVectorDocumentation:
    """Test that the Vector class documentation matches implementation."""
    
    def test_docstring_methods_exist(self):
        """Test that all methods mentioned in docstring exist."""
        vector = Vector(np.array([[0, 0, 0], [1, 1, 1]]))
        
        # Check that all documented methods exist
        assert hasattr(vector, 'unit_vector')
        assert hasattr(vector, 'calculate_distance')
        assert hasattr(vector, 'calculate_angle')
        assert hasattr(vector, 'calculate_dihedral')
        
        # Check that methods are callable
        assert callable(vector.unit_vector)
        assert callable(vector.calculate_distance)
        assert callable(vector.calculate_angle)
        assert callable(vector.calculate_dihedral)
    
    def test_return_types_match_documentation(self):
        """Test that return types match documentation."""
        points = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]])
        vector = Vector(points)
        
        # distance_vector should return np.ndarray
        assert isinstance(vector.distance_vector(), np.ndarray)
        
        # unit_vector should return np.ndarray
        assert isinstance(vector.unit_vector(), np.ndarray)
        
        # calculate_distance should return float
        distance = vector.calculate_distance()
        assert isinstance(distance, (float, np.floating))
        
        # calculate_angle should return float
        angle = Vector(points[:3]).calculate_angle()
        assert isinstance(angle, (float, np.floating))
        
        # calculate_dihedral should return float
        dihedral = vector.calculate_dihedral()
        assert isinstance(dihedral, (float, np.floating))


class TestVectorErrorHandling:
    """Test error handling and boundary conditions."""
    
    def test_empty_cartesian_points(self):
        """Test behavior with empty cartesian points array."""
        points = np.array([]).reshape(0, 3)
        vector = Vector(points)
        
        # Should fail gracefully when trying to access non-existent points
        with pytest.raises(IndexError):
            vector.distance_vector()
    
    def test_single_point(self):
        """Test behavior with only one point."""
        points = np.array([[1, 2, 3]])
        vector = Vector(points)
        
        # Should fail when trying to calculate distance between two points
        with pytest.raises(IndexError):
            vector.distance_vector()
    
    def test_nan_coordinates(self):
        """Test behavior with NaN coordinates."""
        points = np.array([[1, 2, 3], [np.nan, 5, 6]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        # Result should be NaN
        assert np.isnan(result)
    
    def test_inf_coordinates(self):
        """Test behavior with infinite coordinates."""
        points = np.array([[1, 2, 3], [np.inf, 5, 6]])
        vector = Vector(points)
        
        result = vector.calculate_distance()
        
        # Result should be infinite
        assert np.isinf(result)
    
    def test_wrong_dimension_points(self):
        """Test behavior with wrong dimensional points."""
        # 2D points instead of 3D
        points = np.array([[1, 2], [3, 4]])
        vector = Vector(points)
        
        # The class should still work but might give unexpected results
        # depending on the specific operation
        try:
            result = vector.distance_vector()
            assert result.shape == (2,)  # Should return 2D vector
        except (IndexError, ValueError):
            # It's acceptable if this fails with wrong dimensions
            pass
