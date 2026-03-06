"""
Unit tests for geometry constraints module.

This module contains tests for all functions in the geometry_constraints module,
with comprehensive coverage of normal cases, edge cases, and error conditions.
"""

import unittest
import numpy as np
from unittest.mock import Mock, patch
from scipy.spatial.transform import Rotation
from molbar.constraints.geometry_constraints import (
    _define_geometry_constraints,
    _build_neighbor_lists,
    _define_geometry_constraint_optimized,
    _get_ligands_optimized,
    _compute_normalized_coordinates,
    _get_best_order,
    _generate_angle_constraints,
    _generate_dihedral_constraints
)
from molbar.molecule.molecule import Molecule


def create_mock_molecule(n_atoms, cn_matrix, coordinates, geometry_class="tetrahedral", metal_atoms=None):
    """Helper function to create mock molecules for testing."""
    mol = Mock(spec=Molecule)
    mol.n_atoms = n_atoms
    mol.cn_matrix = cn_matrix
    mol.coordinates = coordinates
    mol.metal_atoms = metal_atoms if metal_atoms is not None else set()
    mol.neighbors = [np.where(cn_matrix[i])[0] for i in range(n_atoms)]
    mol.geometry_classes = [geometry_class] + ["None"] * (n_atoms - 1)
    mol.rings = []
    mol.angle_constraints = []
    mol.dihedral_constraints = []
    return mol


class TestBuildNeighborLists(unittest.TestCase):
    """Tests for the _build_neighbor_lists function."""
    
    def test_basic_connectivity(self):
        """Test basic neighbor list construction."""
        cn_matrix = np.array([
            [0, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0]
        ], dtype=bool)
        
        neighbor_lists = _build_neighbor_lists(cn_matrix)
        
        self.assertEqual(len(neighbor_lists), 4)
        np.testing.assert_array_equal(neighbor_lists[0], [1, 2])
        np.testing.assert_array_equal(neighbor_lists[1], [0, 3])
        np.testing.assert_array_equal(neighbor_lists[2], [0, 3])
        np.testing.assert_array_equal(neighbor_lists[3], [1, 2])
    
    def test_empty_matrix(self):
        """Test with empty connectivity matrix."""
        cn_matrix = np.array([], dtype=bool).reshape(0, 0)
        neighbor_lists = _build_neighbor_lists(cn_matrix)
        self.assertEqual(len(neighbor_lists), 0)
    
    def test_isolated_atoms(self):
        """Test with isolated atoms."""
        cn_matrix = np.zeros((3, 3), dtype=bool)
        neighbor_lists = _build_neighbor_lists(cn_matrix)
        
        self.assertEqual(len(neighbor_lists), 3)
        for neighbors in neighbor_lists:
            self.assertEqual(len(neighbors), 0)
    
    def test_fully_connected(self):
        """Test fully connected system."""
        cn_matrix = np.ones((3, 3), dtype=bool) - np.eye(3)
        neighbor_lists = _build_neighbor_lists(cn_matrix)
        
        self.assertEqual(len(neighbor_lists), 3)
        for i, neighbors in enumerate(neighbor_lists):
            expected = list(range(3))
            expected.remove(i)
            np.testing.assert_array_equal(sorted(neighbors), expected)


class TestGetLigandsOptimized(unittest.TestCase):
    """Tests for the _get_ligands_optimized function."""
    
    def test_simple_ligands(self):
        """Test detection of simple single-atom ligands."""
        cn_matrix = np.array([
            [0, 1, 1, 1],  # Central atom connected to three ligands
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0]
        ], dtype=bool)
        
        ligands = _get_ligands_optimized(cn_matrix)
        
        self.assertEqual(len(ligands), 3)
        self.assertIn([1], ligands)
        self.assertIn([2], ligands)
        self.assertIn([3], ligands)
    
    def test_complex_ligands(self):
        """Test detection of multi-atom ligands."""
        cn_matrix = np.array([
            [0, 1, 0, 1, 0],  # Central atom connected to two ligand groups
            [1, 0, 1, 0, 0],  # First ligand group: atoms 1-2
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 1],  # Second ligand group: atoms 3-4
            [0, 0, 0, 1, 0]
        ], dtype=bool)
        
        ligands = _get_ligands_optimized(cn_matrix)
        
        self.assertEqual(len(ligands), 2)
        ligand_sets = [set(ligand) for ligand in ligands]
        self.assertIn({1, 2}, ligand_sets)
        self.assertIn({3, 4}, ligand_sets)
    
    def test_no_ligands(self):
        """Test with isolated central atom."""
        cn_matrix = np.array([[0]], dtype=bool)
        ligands = _get_ligands_optimized(cn_matrix)
        self.assertEqual(len(ligands), 0)
    
    def test_ring_ligand(self):
        """Test detection of ring-shaped ligand."""
        cn_matrix = np.zeros((5, 5), dtype=bool)
        # Central atom (0) connected to ring
        cn_matrix[0, 1] = cn_matrix[1, 0] = True
        # Ring connections: 1-2-3-4-1
        cn_matrix[1, 2] = cn_matrix[2, 1] = True
        cn_matrix[2, 3] = cn_matrix[3, 2] = True
        cn_matrix[3, 4] = cn_matrix[4, 3] = True
        cn_matrix[4, 1] = cn_matrix[1, 4] = True
        
        ligands = _get_ligands_optimized(cn_matrix)
        
        self.assertEqual(len(ligands), 1)
        self.assertEqual(set(ligands[0]), {1, 2, 3, 4})


class TestComputeNormalizedCoordinates(unittest.TestCase):
    """Tests for the _compute_normalized_coordinates function."""
    
    def test_single_atom_ligands(self):
        """Test normalization with single-atom ligands."""
        coordinates = np.array([
            [0.0, 0.0, 0.0],  # Central atom
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0]
        ])
        ligands = [[1], [2], [3]]
        
        coords_norm = _compute_normalized_coordinates(coordinates, ligands)
        
        self.assertEqual(coords_norm.shape, (4, 3))  # Central + 3 normalized ligands
        np.testing.assert_array_equal(coords_norm[0], [0, 0, 0])  # Central atom at origin
        
        # Check normalization
        for i in range(1, 4):
            self.assertAlmostEqual(np.linalg.norm(coords_norm[i]), 1.0)
    
    def test_multi_atom_ligands(self):
        """Test normalization with multi-atom ligands."""
        coordinates = np.array([
            [0.0, 0.0, 0.0],  # Central atom
            [1.0, 0.0, 0.0],  # Ligand 1 atoms
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],  # Ligand 2 atoms
            [0.0, 2.0, 0.0]
        ])
        ligands = [[1, 2], [3, 4]]  # Two ligands with two atoms each
        
        coords_norm = _compute_normalized_coordinates(coordinates, ligands)
        
        self.assertEqual(coords_norm.shape, (3, 3))  # Central + 2 normalized ligand centroids
        np.testing.assert_array_equal(coords_norm[0], [0, 0, 0])
        
        # Check normalization of ligand centroids
        for i in range(1, 3):
            self.assertAlmostEqual(np.linalg.norm(coords_norm[i]), 1.0)
    
    def test_single_ligand(self):
        """Test normalization with single ligand."""
        coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0]
        ])
        ligands = [[1]]
        
        coords_norm = _compute_normalized_coordinates(coordinates, ligands)
        
        self.assertEqual(coords_norm.shape, (2, 3))  # Central + 1 normalized ligand
        np.testing.assert_array_equal(coords_norm[0], [0, 0, 0])
        self.assertAlmostEqual(np.linalg.norm(coords_norm[1]), 1.0)
    
    def test_numerical_stability(self):
        """Test normalization with very small and large coordinates."""
        # Test small coordinates
        coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1e-10, 0.0, 0.0]
        ])
        ligands = [[1]]
        
        coords_norm = _compute_normalized_coordinates(coordinates, ligands)
        self.assertFalse(np.any(np.isnan(coords_norm)))
        self.assertFalse(np.any(np.isinf(coords_norm)))
        
        # Test large coordinates
        coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1e10, 0.0, 0.0]
        ])
        
        coords_norm = _compute_normalized_coordinates(coordinates, ligands)
        self.assertFalse(np.any(np.isnan(coords_norm)))
        self.assertFalse(np.any(np.isinf(coords_norm)))


class TestGetBestOrder(unittest.TestCase):
    """Tests for the _get_best_order function."""
    
    def test_simple_cases(self):
        """Test simple cases that should return early."""
        mol = Mock(spec=Molecule)
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0]
        ])
        reference = {"coordinates": coords.tolist()}
        
        order = _get_best_order(mol, coords, reference, "linear")
        self.assertEqual(order, [0, 1])
    
    def test_symmetric_geometries(self):
        """Test symmetric geometries."""
        mol = Mock(spec=Molecule)
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        reference = {"coordinates": coords.tolist()}
        
        for geom_class in ["tetrahedral", "trigonal_planar", "trigonal_pyramidal"]:
            order = _get_best_order(mol, coords, reference, geom_class)
            self.assertEqual(order, [0, 1, 2, 3])
    
    def test_rotated_structure(self):
        """Test with rotated structure."""
        mol = Mock(spec=Molecule)
        coords = np.array([
            [0.0, 0.0, 0.0],  # Central atom
            [1.0, 0.0, 0.0],  # Square planar ligands
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0]
        ])
        
        # Create random rotation
        angle = np.pi/4  # 45 degrees
        rot_matrix = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
        rotated_coords = coords @ rot_matrix
        
        reference = {"coordinates": coords.tolist()}
        
        order = _get_best_order(mol, rotated_coords, reference, "square_planar")
        
        # Check that the ordered coordinates align well with reference
        aligned_coords = rotated_coords[order]
        _, rmsd = Rotation.align_vectors(aligned_coords[1:], coords[1:])
        self.assertLess(rmsd, 0.1)
    
    def test_mismatched_shapes(self):
        """Test handling of mismatched coordinate shapes."""
        mol = Mock(spec=Molecule)
        coords = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ])
        reference = {"coordinates": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]}
        
        order = _get_best_order(mol, coords, reference, "linear")
        self.assertEqual(order, [0, 1, 2])


class TestGenerateAngleConstraints(unittest.TestCase):
    """Tests for the _generate_angle_constraints function."""
    
    def test_basic_angles(self):
        """Test basic angle constraint generation."""
        central_atom = 0
        global_ligands = [[1], [2], [3]]
        reference = {
            "angles": [
                {"nodes": [1, 0, 2], "angle": 109.5},
                {"nodes": [2, 0, 3], "angle": 109.5},
                {"nodes": [1, 0, 3], "angle": 109.5}
            ]
        }
        
        constraints = _generate_angle_constraints(central_atom, global_ligands, reference)
        
        self.assertEqual(len(constraints), 3)
        for constraint in constraints:
            self.assertIn("nodes", constraint)
            self.assertIn("angle", constraint)
            self.assertEqual(len(constraint["nodes"]), 3)
            self.assertAlmostEqual(constraint["angle"], 109.5 * np.pi / 180.0)
    
    def test_multi_atom_ligands(self):
        """Test angle constraints with multi-atom ligands."""
        central_atom = 0
        global_ligands = [[1, 2], [3, 4]]  # Two ligands with two atoms each
        reference = {
            "angles": [
                {"nodes": [1, 0, 2], "angle": 120.0}
            ]
        }
        
        constraints = _generate_angle_constraints(central_atom, global_ligands, reference)
        
        self.assertGreater(len(constraints), 0)
        for constraint in constraints:
            self.assertEqual(constraint["nodes"][1], central_atom)
            self.assertAlmostEqual(constraint["angle"], 120.0 * np.pi / 180.0)
    
    def test_empty_reference(self):
        """Test with empty reference angles."""
        central_atom = 0
        global_ligands = [[1], [2]]
        # Test both empty dict and missing angles key
        for reference in [{}, {"other_key": []}]:
            constraints = _generate_angle_constraints(central_atom, global_ligands, reference)
            self.assertEqual(len(constraints), 0)
    
    def test_invalid_indices(self):
        """Test with invalid ligand indices in reference."""
        central_atom = 0
        global_ligands = [[1]]  # Only one ligand
        reference = {
            "angles": [
                {"nodes": [1, 0, 2], "angle": 120.0}  # Invalid index 2
            ]
        }
        
        constraints = _generate_angle_constraints(central_atom, global_ligands, reference)
        self.assertEqual(len(constraints), 0)


class TestGenerateDihedralConstraints(unittest.TestCase):
    """Tests for the _generate_dihedral_constraints function."""
    
    def test_planar_geometry(self):
        """Test dihedral constraints for planar geometry."""
        central_atom = 0
        global_ligands = [[1], [2], [3]]
        reference = {"dihedrals": [{"nodes": [1, 0, 2, 3], "dihedral": 180.0}]}
        constraints = _generate_dihedral_constraints(
            central_atom, global_ligands, reference
        )
        
        self.assertGreater(len(constraints), 0)
        for constraint in constraints:
            self.assertEqual(len(constraint["nodes"]), 4)
            self.assertEqual(constraint["nodes"][1], central_atom)
    

    def test_insufficient_ligands(self):
        """Test with insufficient ligands for dihedral."""
        reference = {"dihedrals": [{"nodes": [1, 0, 2, 3], "dihedral": 180.0}]}
        central_atom = 0
        global_ligands = [[1], [2]]
        
        constraints = _generate_dihedral_constraints(
            central_atom, global_ligands, reference)
        
        self.assertEqual(len(constraints), 0)
    
    def test_t_shaped_geometry(self):
        """Test dihedral constraints for T-shaped geometry."""
        central_atom = 0
        reference = {"dihedrals": [{"nodes": [1, 0, 2, 3], "dihedral": 180.0}]}
        global_ligands = [[1], [2], [3]]
        
        constraints = _generate_dihedral_constraints(
            central_atom, global_ligands, reference
        )
        
        self.assertGreater(len(constraints), 0)
        for constraint in constraints:
            self.assertEqual(len(constraint["nodes"]), 4)
            self.assertEqual(constraint["nodes"][1], central_atom)


class TestDefineGeometryConstraints(unittest.TestCase):
    """Integration tests for the main _define_geometry_constraints function."""
    
    def test_tetrahedral_geometry(self):
        """Test constraint generation for tetrahedral geometry."""
        # Create mock molecule with tetrahedral geometry
        cn_matrix = np.array([
            [0, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0]
        ])
        coordinates = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0]
        ])
        
        mol = create_mock_molecule(5, cn_matrix, coordinates, "tetrahedral")
        
        # Mock the config
        mock_reference = {
            "coordinates": coordinates.tolist(),
            "angles": [{"nodes": [1, 0, 2], "angle": 109.5}],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"tetrahedral": mock_reference}
            }
            
            _define_geometry_constraints(mol)
        
        self.assertGreater(len(mol.angle_constraints), 0)
    
    def test_empty_molecule(self):
        """Test constraint generation for empty molecule."""
        mol = create_mock_molecule(0, np.array([]), np.array([]))
        _define_geometry_constraints(mol)
        
        self.assertEqual(len(mol.angle_constraints), 0)
        self.assertEqual(len(mol.dihedral_constraints), 0)
    
    def test_metal_center(self):
        """Test constraint generation for metal center."""
        # Create octahedral geometry with more realistic coordinates
        # Star-shaped connectivity: only central atom (0) connected to ligands (1-6)
        cn_matrix = np.zeros((7, 7))
        cn_matrix[0, 1:] = 1  # Central atom connected to all ligands
        cn_matrix[1:, 0] = 1  # Ligands connected to central atom
        coordinates = np.array([
            [0.0, 0.0, 0.0],    # Metal center
            [1.0, 0.0, 0.0],    # +x
            [-1.0, 0.0, 0.0],   # -x
            [0.0, 1.0, 0.0],    # +y
            [0.0, -1.0, 0.0],   # -y
            [0.0, 0.0, 1.0],    # +z
            [0.0, 0.0, -1.0]    # -z
        ])
        mol = create_mock_molecule(7, cn_matrix, coordinates, "octahedral", metal_atoms={0})
        mol.priorities = np.arange(7)  # Add required priorities
        
        # Create octahedral reference with 90° angles
        mock_reference = {
            "coordinates": coordinates.tolist(),
            "angles": [
                {"nodes": [1, 0, 3], "angle": 90.0},
                {"nodes": [1, 0, 5], "angle": 90.0},
                {"nodes": [3, 0, 5], "angle": 90.0}
            ],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            def mock_get(key):
                if key == "geometry":
                    return {"ideal_geometries": {"octahedral": mock_reference}}
                return {}
            mock_config.get.side_effect = mock_get
            
            _define_geometry_constraints(mol)
        
        # Should generate multiple angle constraints for octahedral geometry
        self.assertGreaterEqual(len(mol.angle_constraints), 3)
    
    def test_error_handling(self):
        """Test error handling with invalid configuration."""
        cn_matrix = np.array([[0, 1], [1, 0]])
        coordinates = np.array([[0, 0, 0], [1, 0, 0]])
        mol = create_mock_molecule(2, cn_matrix, coordinates, "invalid_geometry")
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = None
            
            # Should handle gracefully
            _define_geometry_constraints(mol)
        
        self.assertEqual(len(mol.angle_constraints), 0)
        self.assertEqual(len(mol.dihedral_constraints), 0)


if __name__ == '__main__':
    unittest.main()
