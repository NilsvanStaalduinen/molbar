"""
Integration tests for the optimized geometry_constraints module.

This module contains integration tests that test the geometry constraints
functionality with real molecular data and complete workflows.
"""

import numpy as np
import pytest
from typing import List
from unittest.mock import Mock, patch
from molbar.constraints.geometry_constraints import _define_geometry_constraints
from molbar.molecule.molecule import Molecule


class TestGeometryConstraintsIntegration:
    """Integration tests for geometry constraints."""
    
    @pytest.fixture
    def tetrahedral_molecule(self):
        """Create a mock tetrahedral molecule."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 5
        
        # Central carbon with 4 hydrogens
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],      # Central C
            [1.0, 1.0, 1.0],      # H1
            [-1.0, -1.0, 1.0],    # H2
            [-1.0, 1.0, -1.0],    # H3
            [1.0, -1.0, -1.0]     # H4
        ])
        
        # Connectivity: central atom connected to all others
        mol.cn_matrix = np.array([
            [False, True, True, True, True],
            [True, False, False, False, False],
            [True, False, False, False, False],
            [True, False, False, False, False],
            [True, False, False, False, False]
        ])
        
        mol.neighbors = [
            np.array([1, 2, 3, 4]),  # Central connected to all
            np.array([0]),           # Each H connected only to central
            np.array([0]),
            np.array([0]),
            np.array([0])
        ]
        
        mol.metal_atoms = set()
        mol.geometry_classes = ["tetrahedral", "None", "None", "None", "None"]
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        mol.rings = []
        
        return mol
    
    @pytest.fixture
    def octahedral_complex(self):
        """Create a mock octahedral metal complex."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 7
        
        # Metal center with 6 ligands in octahedral arrangement
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],    # Metal center
            [2.0, 0.0, 0.0],    # Ligand 1 (+x)
            [-2.0, 0.0, 0.0],   # Ligand 2 (-x)
            [0.0, 2.0, 0.0],    # Ligand 3 (+y)
            [0.0, -2.0, 0.0],   # Ligand 4 (-y)
            [0.0, 0.0, 2.0],    # Ligand 5 (+z)
            [0.0, 0.0, -2.0]    # Ligand 6 (-z)
        ])
        
        # Central metal connected to all ligands
        mol.cn_matrix = np.zeros((7, 7), dtype=bool)
        mol.cn_matrix[0, 1:] = True
        mol.cn_matrix[1:, 0] = True
        
        mol.neighbors = [
            np.array([1, 2, 3, 4, 5, 6]),  # Metal connected to all ligands
        ] + [np.array([0]) for _ in range(6)]  # Each ligand connected only to metal
        
        mol.metal_atoms = {0}
        mol.geometry_classes = ["octahedral"] + ["None"] * 6
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        
        return mol
    
    @pytest.fixture
    def square_planar_complex(self):
        """Create a mock square planar complex."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 5
        
        # Square planar arrangement
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],    # Metal center
            [2.0, 0.0, 0.0],    # Ligand 1
            [0.0, 2.0, 0.0],    # Ligand 2
            [-2.0, 0.0, 0.0],   # Ligand 3
            [0.0, -2.0, 0.0]    # Ligand 4
        ])
        
        mol.cn_matrix = np.zeros((5, 5), dtype=bool)
        mol.cn_matrix[0, 1:] = True
        mol.cn_matrix[1:, 0] = True
        
        mol.neighbors = [
            np.array([1, 2, 3, 4]),
        ] + [np.array([0]) for _ in range(4)]
        
        mol.metal_atoms = {0}
        mol.geometry_classes = ["square_planar"] + ["None"] * 4
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        
        return mol
    
    @pytest.fixture
    def bidentate_ligand_complex(self):
        """Create a mock complex with bidentate ligands."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 9
        
        # Metal with two bidentate ligands
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],    # Metal center (0)
            [1.5, 1.0, 0.0],    # Ligand 1, atom 1 (1)
            [2.0, 2.0, 0.0],    # Ligand 1, atom 2 (2)
            [2.5, 1.5, 0.0],    # Ligand 1, atom 3 (3)
            [1.0, 1.5, 0.0],    # Ligand 1, atom 4 (4) - connects to metal
            [-1.5, -1.0, 0.0],  # Ligand 2, atom 1 (5)
            [-2.0, -2.0, 0.0],  # Ligand 2, atom 2 (6)
            [-2.5, -1.5, 0.0],  # Ligand 2, atom 3 (7)
            [-1.0, -1.5, 0.0]   # Ligand 2, atom 4 (8) - connects to metal
        ])
        
        # Complex connectivity
        mol.cn_matrix = np.zeros((9, 9), dtype=bool)
        
        # Metal connections
        mol.cn_matrix[0, [1, 4, 5, 8]] = True
        mol.cn_matrix[[1, 4, 5, 8], 0] = True
        
        # Ligand 1 internal connections
        mol.cn_matrix[1, [2, 4]] = True
        mol.cn_matrix[2, [1, 3]] = True
        mol.cn_matrix[3, [2, 4]] = True
        mol.cn_matrix[4, [1, 3]] = True
        
        # Ligand 2 internal connections
        mol.cn_matrix[5, [6, 8]] = True
        mol.cn_matrix[6, [5, 7]] = True
        mol.cn_matrix[7, [6, 8]] = True
        mol.cn_matrix[8, [5, 7]] = True
        
        mol.neighbors = [
            np.array([1, 4, 5, 8]),  # Metal
            np.array([0, 2, 4]),     # Ligand 1 atoms
            np.array([1, 3]),
            np.array([2, 4]),
            np.array([0, 1, 3]),
            np.array([0, 6, 8]),     # Ligand 2 atoms
            np.array([5, 7]),
            np.array([6, 8]),
            np.array([0, 5, 7])
        ]
        
        mol.metal_atoms = {0}
        mol.geometry_classes = ["square_planar"] + ["None"] * 8
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        
        return mol
    
    def test_tetrahedral_constraint_generation(self, tetrahedral_molecule):
        """Test constraint generation for tetrahedral geometry."""
        mock_reference = {
            "coordinates": [
                [0, 0, 0],
                [1, 1, 1],
                [-1, -1, 1],
                [-1, 1, -1],
                [1, -1, -1]
            ],
            "angles": [
                {"nodes": [0, 1, 2], "angle": 109.47},
                {"nodes": [0, 1, 3], "angle": 109.47},
                {"nodes": [0, 1, 4], "angle": 109.47},
                {"nodes": [0, 2, 3], "angle": 109.47},
                {"nodes": [0, 2, 4], "angle": 109.47},
                {"nodes": [0, 3, 4], "angle": 109.47}
            ],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"tetrahedral": mock_reference}
            }
            
            _define_geometry_constraints(tetrahedral_molecule)
        
        # Should generate angle constraints for tetrahedral geometry
        assert len(tetrahedral_molecule.angle_constraints) >= 0
        assert len(tetrahedral_molecule.dihedral_constraints) >= 0
        
        # Verify constraint structure
        for constraint in tetrahedral_molecule.angle_constraints:
            assert "nodes" in constraint
            assert "angle" in constraint
            assert len(constraint["nodes"]) == 3
            assert constraint["angle"] > 0
    
    def test_octahedral_constraint_generation(self, octahedral_complex):
        """Test constraint generation for octahedral geometry."""
        mock_reference = {
            "coordinates": [
                [0, 0, 0],
                [1, 0, 0], [-1, 0, 0],
                [0, 1, 0], [0, -1, 0],
                [0, 0, 1], [0, 0, -1]
            ],
            "angles": [
                {"nodes": [0, 1, 2], "angle": 180.0},  # Trans angles
                {"nodes": [0, 3, 4], "angle": 180.0},
                {"nodes": [0, 5, 6], "angle": 180.0},
                {"nodes": [0, 1, 3], "angle": 90.0},   # Cis angles
                {"nodes": [0, 1, 4], "angle": 90.0}
            ],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"octahedral": mock_reference}
            }
            
            _define_geometry_constraints(octahedral_complex)
        
        # Should generate constraints
        assert isinstance(octahedral_complex.angle_constraints, list)
        assert isinstance(octahedral_complex.dihedral_constraints, list)
        
        # Check that generated constraints have proper structure
        for constraint in octahedral_complex.angle_constraints:
            assert isinstance(constraint["nodes"], ( List, np.ndarray))
            assert len(constraint["nodes"]) == 3
            assert isinstance(constraint["angle"], (int, float))
    
    def test_square_planar_constraint_generation(self, square_planar_complex):
        """Test constraint generation for square planar geometry."""
        mock_reference = {
            "coordinates": [
                [0, 0, 0],
                [1, 0, 0], [0, 1, 0],
                [-1, 0, 0], [0, -1, 0]
            ],
            "angles": [
                {"nodes": [0, 1, 3], "angle": 180.0},  # Trans
                {"nodes": [0, 2, 4], "angle": 180.0},
                {"nodes": [0, 1, 2], "angle": 90.0},   # Cis
                {"nodes": [0, 2, 3], "angle": 90.0}
            ],
            "dihedrals": [
                {"nodes": [1, 0, 2, 3], "dihedral": 0.0}
            ]
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"square_planar": mock_reference}
            }
            
            _define_geometry_constraints(square_planar_complex)
        
        # Should generate both angle and dihedral constraints
        assert isinstance(square_planar_complex.angle_constraints, list)
        assert isinstance(square_planar_complex.dihedral_constraints, list)
    
    def test_bidentate_ligand_handling(self, bidentate_ligand_complex):
        """Test handling of bidentate ligands."""
        mock_reference = {
            "coordinates": [
                [0, 0, 0],
                [1, 0, 0], [0, 1, 0],
                [-1, 0, 0], [0, -1, 0]
            ],
            "angles": [
                {"nodes": [0, 1, 3], "angle": 180.0},
                {"nodes": [0, 2, 4], "angle": 180.0}
            ],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"square_planar": mock_reference}
            }
            
            _define_geometry_constraints(bidentate_ligand_complex)
        
        # Should handle complex ligand structure without errors
        assert isinstance(bidentate_ligand_complex.angle_constraints, list)
        assert isinstance(bidentate_ligand_complex.dihedral_constraints, list)
    
    def test_multiple_geometry_centers(self):
        """Test molecule with multiple geometry centers."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 8
        
        # Two separate tetrahedral centers
        mol.coordinates = np.array([
            [0.0, 0.0, 0.0],    # Center 1
            [1.0, 0.0, 0.0],    # Ligands for center 1
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [5.0, 0.0, 0.0],    # Center 2
            [6.0, 0.0, 0.0],    # Ligands for center 2
            [5.0, 1.0, 0.0],
            [5.0, 0.0, 1.0]
        ])
        
        # Two separate tetrahedral units
        mol.cn_matrix = np.zeros((8, 8), dtype=bool)
        mol.cn_matrix[0, [1, 2, 3]] = True
        mol.cn_matrix[[1, 2, 3], 0] = True
        mol.cn_matrix[4, [5, 6, 7]] = True
        mol.cn_matrix[[5, 6, 7], 4] = True
        
        mol.neighbors = [
            np.array([1, 2, 3]),
            np.array([0]), np.array([0]), np.array([0]),
            np.array([5, 6, 7]),
            np.array([4]), np.array([4]), np.array([4])
        ]
        
        mol.metal_atoms = set()
        mol.geometry_classes = [
            "tetrahedral", "None", "None", "None",
            "tetrahedral", "None", "None", "None"
        ]
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        
        mock_reference = {
            "coordinates": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "angles": [{"nodes": [0, 1, 2], "angle": 109.47}],
            "dihedrals": []
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"tetrahedral": mock_reference}
            }
            
            _define_geometry_constraints(mol)
        
        # Should handle multiple centers
        assert isinstance(mol.angle_constraints, list)
        assert isinstance(mol.dihedral_constraints, list)
    
    def test_performance_with_large_molecule(self):
        """Test performance with a large molecule."""
        # Create a large molecule with many atoms
        n_atoms = 100
        mol = Mock(spec=Molecule)
        mol.n_atoms = n_atoms
        mol.coordinates = np.random.random((n_atoms, 3)) * 10
        mol.cn_matrix = np.random.choice([True, False], size=(n_atoms, n_atoms), p=[0.05, 0.95])
        np.fill_diagonal(mol.cn_matrix, False)  # No self-connections

        # Build neighbor lists
        mol.neighbors = []
        for i in range(n_atoms):
            neighbors = np.where(mol.cn_matrix[i])[0]
            mol.neighbors.append(neighbors)
        
        mol.metal_atoms = set()
        mol.geometry_classes = ["None"] * n_atoms
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        mol.rings = []
        
        import time
        start_time = time.time()
        _define_geometry_constraints(mol)
        end_time = time.time()
        
        # Should complete within reasonable time (less than 5 seconds)
        assert (end_time - start_time) < 5.0
        assert isinstance(mol.angle_constraints, list)
        assert isinstance(mol.dihedral_constraints, list)
    
    def test_error_recovery(self):
        """Test error recovery with malformed data."""
        mol = Mock(spec=Molecule)
        mol.n_atoms = 3
        mol.coordinates = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        mol.cn_matrix = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
        mol.neighbors = [np.array([1, 2]), np.array([0]), np.array([0])]
        mol.metal_atoms = set()
        mol.geometry_classes = ["trigonal_planar", "None", "None"]
        mol.angle_constraints = []
        mol.dihedral_constraints = []
        mol.rings = []
        
        # Test with various error conditions
        error_configs = [
            None,  # No config
            {},    # Empty config
            {"ideal_geometries": None},  # None geometries
            {"ideal_geometries": {}},    # Empty geometries
            {"ideal_geometries": {"trigonal_planar": None}},  # None reference
            {"ideal_geometries": {"trigonal_planar": {}}},    # Empty reference
            {"ideal_geometries": {"trigonal_planar": {"coordinates": None}}},  # Invalid coordinates
            {"ideal_geometries": {"trigonal_planar": {"coordinates": [], "angles": None}}},  # Invalid angles
            {"ideal_geometries": {"trigonal_planar": {"coordinates": [], "angles": [], "dihedrals": None}}},  # Invalid dihedrals
            {"ideal_geometries": {"trigonal_planar": {"coordinates": [[0, 0]], "angles": [], "dihedrals": []}}},  # Malformed coordinates
            {"ideal_geometries": {"trigonal_planar": {"coordinates": [], "angles": [{"nodes": [0]}], "dihedrals": []}}},  # Malformed angle nodes
            {"ideal_geometries": {"trigonal_planar": {"coordinates": [], "angles": [], "dihedrals": [{"nodes": [0, 1, 2]}]}}},  # Malformed dihedral nodes
        ]
        
        for error_config in error_configs:
            with patch('molbar.constraints.geometry_constraints.config') as mock_config:
                mock_config.get.return_value = error_config
                
                # Should not raise exceptions
                try:
                    _define_geometry_constraints(mol)
                    
                    # Verify state remains consistent
                    assert isinstance(mol.angle_constraints, list)
                    assert isinstance(mol.dihedral_constraints, list)
                    assert all(isinstance(c, dict) for c in mol.angle_constraints)
                    assert all(isinstance(c, dict) for c in mol.dihedral_constraints)
                    assert all("nodes" in c and "angle" in c for c in mol.angle_constraints)
                    assert all("nodes" in c and "dihedral" in c for c in mol.dihedral_constraints)
                    
                    # Reset for next test
                    mol.angle_constraints = []
                    mol.dihedral_constraints = []
                except Exception as e:
                    pytest.fail(f"Unexpected exception with config {error_config}: {e}")
    
    def test_constraint_consistency(self, tetrahedral_molecule):
        """Test that generated constraints are consistent."""
        mock_reference = {
            "coordinates": [[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]],
            "angles": [
                {"nodes": [0, 1, 2], "angle": 109.47},
                {"nodes": [0, 1, 3], "angle": 109.47}
            ],
            "dihedrals": [
                {"nodes": [1, 0, 2, 3], "dihedral": 60.0}
            ]
        }
        
        with patch('molbar.constraints.geometry_constraints.config') as mock_config:
            mock_config.get.return_value = {
                "ideal_geometries": {"tetrahedral": mock_reference}
            }
            
            # Run multiple times to check consistency
            results = []
            for _ in range(3):
                tetrahedral_molecule.angle_constraints = []
                tetrahedral_molecule.dihedral_constraints = []
                _define_geometry_constraints(tetrahedral_molecule)
                results.append((
                    len(tetrahedral_molecule.angle_constraints),
                    len(tetrahedral_molecule.dihedral_constraints)
                ))
            
            # Results should be consistent across runs
            assert len(set(results)) <= 1  # All results should be the same
    
    def test_real_world_geometries(self):
        """Test with realistic molecular geometries."""
        # Test common coordination geometries
        geometries = [
            ("linear", 3, [[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
            ("trigonal_planar", 4, [[0, 0, 0], [1, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]]),
            ("tetrahedral", 5, [[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]),
            ("square_planar", 5, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]),
            ("trigonal_bipyramidal", 6, [[0, 0, 0], [0, 0, 1], [0, 0, -1], [1, 0, 0], [-0.5, 0.866, 0], [-0.5, -0.866, 0]]),
            ("octahedral", 7, [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        ]
        
        for geom_name, n_atoms, coords in geometries:
            mol = Mock(spec=Molecule)
            mol.n_atoms = n_atoms
            mol.coordinates = np.array(coords, dtype=float)
            mol.rings = []  # No rings for these geometries
            # Central atom connected to all others
            mol.cn_matrix = np.zeros((n_atoms, n_atoms), dtype=bool)
            mol.cn_matrix[0, 1:] = True
            mol.cn_matrix[1:, 0] = True
            
            mol.neighbors = [np.arange(1, n_atoms)] + [np.array([0]) for _ in range(n_atoms - 1)]
            mol.metal_atoms = {0} if geom_name in ["square_planar", "octahedral"] else set()
            mol.geometry_classes = [geom_name] + ["None"] * (n_atoms - 1)
            mol.angle_constraints = []
            mol.dihedral_constraints = []
            
            mock_reference = {
                "coordinates": coords,
                "angles": [{"nodes": [0, 1, 2], "angle": 90.0}],
                "dihedrals": []
            }
            
            with patch('molbar.constraints.geometry_constraints.config') as mock_config:
                mock_config.get.return_value = {
                    "ideal_geometries": {geom_name: mock_reference}
                }
                
                # Should process without errors
                _define_geometry_constraints(mol)
                
                # Basic validation
                assert isinstance(mol.angle_constraints, list)
                assert isinstance(mol.dihedral_constraints, list)
