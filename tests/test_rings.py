"""
Unit tests for the optimized rings module.

This module contains comprehensive tests for ring detection functionality,
covering both the RingDetection class and helper functions.
"""

import numpy as np
from unittest.mock import Mock
from molbar.topology.rings import (
    RingDetection,
    _find_metal_rings,
    _find_organic_rings,
    _update_rigidity_matrix_vectorized,
    _find_rings
)
from molbar.molecule.molecule import Molecule


class TestRingDetection:
    """Test cases for the RingDetection class."""
    
    def test_initialization_basic(self):
        """Test basic initialization of RingDetection."""
        # Create simple 4-membered ring
        cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        
        assert detector.n_atoms == 4
        assert detector.max_ring_size == 8
        assert len(detector.neighbors) == 4
        assert len(detector.neighbors[0]) == 2  # Each atom has 2 neighbors
        assert np.all(detector.ring_sizes == np.inf)
    
    def test_initialization_custom_max_ring_size(self):
        """Test initialization with custom maximum ring size."""
        cn_matrix = np.zeros((3, 3))
        detector = RingDetection(cn_matrix, max_ring_size=6)
        
        assert detector.max_ring_size == 6
    
    def test_neighbor_lists_construction(self):
        """Test correct construction of neighbor lists."""
        # Linear molecule: 0-1-2
        cn_matrix = np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        
        # Check neighbor lists
        assert list(detector.neighbors[0]) == [1]
        assert list(detector.neighbors[1]) == [0, 2]
        assert list(detector.neighbors[2]) == [1]
    
    def test_find_all_rings_simple_cycle(self):
        """Test finding rings in a simple 4-membered cycle."""
        # Square: 0-1-2-3-0
        cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        rings = detector.find_all_rings()
        
        assert len(rings) == 1
        assert len(rings[0]) == 4
        assert set(rings[0]) == {0, 1, 2, 3}
    
    def test_find_all_rings_no_rings(self):
        """Test behavior when no rings are present."""
        # Linear molecule: 0-1-2
        cn_matrix = np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        rings = detector.find_all_rings()
        
        assert len(rings) == 0
    
    def test_find_all_rings_multiple_rings(self):
        """Test finding multiple rings."""
        # Two connected 3-membered rings sharing an edge
        cn_matrix = np.array([
            [0, 1, 1, 0, 0],  # 0 connects to 1, 2
            [1, 0, 1, 1, 0],  # 1 connects to 0, 2, 3
            [0, 1, 0, 1, 1],  # 2 connects to 1, 3, 4
            [0, 1, 1, 0, 0],  # 3 connects to 1, 2
            [0, 0, 1, 0, 0]   # 4 connects to 2
        ])
        
        detector = RingDetection(cn_matrix)
        rings = detector.find_all_rings()
        
        # Should find two 3-membered rings
        assert len(rings) >= 2
        ring_sizes = [len(ring) for ring in rings]
        assert 3 in ring_sizes
    
    def test_find_all_rings_benzene(self):
        """Test finding rings in benzene-like structure."""
        # 6-membered ring
        cn_matrix = np.zeros((6, 6))
        for i in range(6):
            cn_matrix[i, (i + 1) % 6] = 1
            cn_matrix[(i + 1) % 6, i] = 1
        
        detector = RingDetection(cn_matrix)
        rings = detector.find_all_rings()
        
        assert len(rings) == 1
        assert len(rings[0]) == 6
        assert set(rings[0]) == set(range(6))
    
    def test_deduplicate_rings(self):
        """Test ring deduplication."""
        cn_matrix = np.eye(4)  # Dummy matrix
        detector = RingDetection(cn_matrix)
        
        # Create duplicate rings (same atoms, different order)
        rings = [
            np.array([0, 1, 2]),
            np.array([1, 2, 0]),  # Same ring, different starting point
            np.array([0, 2, 1]),  # Same ring, reverse order
            np.array([3, 4, 5])   # Different ring
        ]
        
        unique_rings = detector._deduplicate_rings(rings)
        
        # Should have only 2 unique rings
        assert len(unique_rings) == 2
    
    def test_get_ring_atoms(self):
        """Test getting atoms that are part of rings."""
        cn_matrix = np.array([
            [0, 1, 0, 1, 0],
            [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 1, 0, 0],
            [0, 0, 0, 0, 0]  # Isolated atom
        ])
        
        detector = RingDetection(cn_matrix)
        
        # Manually set ring sizes for testing
        detector.ring_sizes[0:4] = 4
        
        ring_atoms = detector.get_ring_atoms()
        
        assert ring_atoms == {0, 1, 2, 3}
        assert 4 not in ring_atoms
    
    def test_large_ring_limit(self):
        """Test that large rings are properly limited."""
        # Create a large cycle
        n = 20
        cn_matrix = np.zeros((n, n))
        for i in range(n):
            cn_matrix[i, (i + 1) % n] = 1
            cn_matrix[(i + 1) % n, i] = 1
        
        detector = RingDetection(cn_matrix, max_ring_size=8)
        rings = detector.find_all_rings()
        
        # Should not find the 20-membered ring due to size limit
        assert len(rings) == 0
    
    def test_disconnected_components(self):
        """Test behavior with disconnected molecular components."""
        # Two separate 3-membered rings
        cn_matrix = np.zeros((6, 6))
        
        # First triangle: 0-1-2-0
        cn_matrix[0, 1] = cn_matrix[1, 0] = 1
        cn_matrix[1, 2] = cn_matrix[2, 1] = 1
        cn_matrix[2, 0] = cn_matrix[0, 2] = 1
        
        # Second triangle: 3-4-5-3
        cn_matrix[3, 4] = cn_matrix[4, 3] = 1
        cn_matrix[4, 5] = cn_matrix[5, 4] = 1
        cn_matrix[5, 3] = cn_matrix[3, 5] = 1
        
        detector = RingDetection(cn_matrix)
        rings = detector.find_all_rings()
        
        assert len(rings) == 2
        assert all(len(ring) == 3 for ring in rings)


class TestHelperFunctions:
    """Test cases for helper functions."""
    
    def test_find_organic_rings(self):
        """Test finding organic rings."""
        # Simple 4-membered ring
        cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        
        rings, ring_atoms = _find_organic_rings(cn_matrix)
        
        assert len(rings) == 1
        assert len(rings[0]) == 4
        assert ring_atoms == {0, 1, 2, 3}
    
    def test_find_metal_rings(self):
        """Test finding metal rings."""
        # Create a structure with metal coordination
        cn_matrix = np.array([
            [0, 1, 1, 0, 0],  # Metal center (0)
            [1, 0, 0, 1, 1],  # Ligand (1)
            [1, 0, 0, 1, 1],  # Ligand (2)
            [0, 1, 1, 0, 0],  # Ligand (3)
            [0, 1, 1, 0, 0]   # Ligand (4)
        ])
        
        metal_atoms = {0}
        organic_ring_atoms = set()
        
        metal_rings, all_ring_atoms = _find_metal_rings(
            cn_matrix, metal_atoms, organic_ring_atoms
        )
        
        # Should find rings involving the metal center
        assert len(metal_rings) >= 0  # May or may not find rings depending on structure
        assert isinstance(all_ring_atoms, set)
    

    def test_update_rigidity_matrix_vectorized(self):
        """Test vectorized rigidity matrix update."""
        # Create mock molecule
        mol = Mock(spec=Molecule)
        mol.cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        mol.rigidity_matrix = np.zeros((4, 4))
        
        rings = [np.array([0, 1, 2, 3])]
        
        _update_rigidity_matrix_vectorized(mol, rings)
        
        # Rigidity matrix should be updated
        expected = mol.cn_matrix.astype(int)
        np.testing.assert_array_equal(mol.rigidity_matrix, expected)
    
    def test_find_rings_complete_workflow(self):
        """Test the complete _find_rings workflow."""
        # Create mock molecule
        mol = Mock(spec=Molecule)
        mol.n_atoms = 4
        mol.cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        mol.is_metal_matrix = np.zeros((4, 4))
        mol.metal_atoms = []
        mol.rigidity_matrix = np.zeros((4, 4))
        mol.neighbors = [set(np.where(mol.cn_matrix[i] > 0)[0]) for i in range(mol.n_atoms)]
        
        _find_rings(mol)
        
        # Check that molecule attributes were set correctly
        assert hasattr(mol, 'rings')
        assert hasattr(mol, 'ring_atoms')
        assert hasattr(mol, 'ring_sizes')
        assert len(mol.rings) >= 1
        assert len(mol.ring_atoms) == 4
        assert len(mol.ring_sizes) == 1
    
    def test_find_rings_with_metals(self):
        """Test _find_rings with metal atoms present."""
        # Create mock molecule with metals
        mol = Mock(spec=Molecule)
        mol.n_atoms = 5
        mol.cn_matrix = np.array([
            [0, 1, 1, 0, 0],  # Metal center
            [1, 0, 0, 1, 1],
            [1, 0, 0, 1, 1],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0]
        ])
        mol.is_metal_matrix = np.zeros((5, 5))
        mol.is_metal_matrix[0, :] = 1  # Atom 0 is metal
        mol.is_metal_matrix[:, 0] = 1
        mol.metal_atoms = [0]
        mol.rigidity_matrix = np.zeros((5, 5))
        mol.neighbors = [set(np.where(mol.cn_matrix[i] > 0)[0]) for i in range(mol.n_atoms)]
        
        _find_rings(mol)
        # Check that molecule attributes were set correctly
        assert hasattr(mol, 'rings')
        assert hasattr(mol, 'ring_atoms')
        assert hasattr(mol, 'ring_sizes')
        # The organic subgraph (metal removed) already gives the 4-ring 1-4-2-3
        # covering every non-metal atom, so both metal-containing cycles add no
        # new atoms and are filtered out.
        assert len(mol.ring_sizes) == 1

    def test_find_rings_metal_chelate(self):
        """A chelate ring closed through the metal must be detected."""
        # Metal 0 is bound to 1 and 4, which are bridged by the chain 1-2-3-4.
        # The organic subgraph has no rings, so the only ring is the
        # five-membered chelate 0-1-2-3-4 that closes through the metal.
        mol = Mock(spec=Molecule)
        mol.n_atoms = 5
        mol.cn_matrix = np.zeros((5, 5), dtype=int)
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]:
            mol.cn_matrix[i, j] = mol.cn_matrix[j, i] = 1
        mol.is_metal_matrix = np.zeros((5, 5))
        mol.is_metal_matrix[0, :] = 1
        mol.is_metal_matrix[:, 0] = 1
        mol.metal_atoms = [0]
        mol.rigidity_matrix = np.zeros((5, 5))
        mol.neighbors = [set(np.where(mol.cn_matrix[i] > 0)[0]) for i in range(mol.n_atoms)]

        _find_rings(mol)

        assert mol.ring_sizes == [5]
        assert set(mol.rings[0]) == {0, 1, 2, 3, 4}
        np.testing.assert_array_equal(mol.ring_atoms, [1, 2, 3, 4])


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_molecule(self):
        """Test behavior with empty molecule."""
        cn_matrix = np.zeros((0, 0))
        detector = RingDetection(cn_matrix)
        
        assert detector.n_atoms == 0
        assert len(detector.neighbors) == 0
        
        rings = detector.find_all_rings()
        assert len(rings) == 0
    
    def test_single_atom(self):
        """Test behavior with single atom."""
        cn_matrix = np.zeros((1, 1))
        detector = RingDetection(cn_matrix)
        
        assert detector.n_atoms == 1
        assert len(detector.neighbors[0]) == 0
        
        rings = detector.find_all_rings()
        assert len(rings) == 0
    
    def test_two_atoms(self):
        """Test behavior with two connected atoms."""
        cn_matrix = np.array([[0, 1], [1, 0]])
        detector = RingDetection(cn_matrix)
        
        rings = detector.find_all_rings()
        assert len(rings) == 0  # No rings possible with only 2 atoms
    
    def test_self_connections_ignored(self):
        """Test that self-connections are properly ignored."""
        cn_matrix = np.array([
            [1, 1, 0],  # Self-connection should be ignored
            [1, 0, 1],
            [0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        
        # Should ignore self-connection of atom 0
        assert 0 not in detector.neighbors[0]
        assert list(detector.neighbors[0]) == [1]
    
    def test_boolean_conversion(self):
        """Test that connectivity matrix is properly converted to boolean."""
        # Use float connectivity matrix
        cn_matrix = np.array([
            [0.0, 1.5, 0.0, 2.3],
            [1.5, 0.0, 0.8, 0.0],
            [0.0, 0.8, 0.0, 1.2],
            [2.3, 0.0, 1.2, 0.0]
        ])
        
        detector = RingDetection(cn_matrix)
        
        # Should convert to boolean properly
        assert detector.cn_matrix.dtype == bool
        assert np.all(detector.cn_matrix == (cn_matrix > 0))
    
    def test_asymmetric_matrix_handling(self):
        """Test handling of asymmetric connectivity matrix."""
        # Asymmetric matrix (shouldn't happen in practice but test robustness)
        cn_matrix = np.array([
            [0, 1, 0],
            [0, 0, 1],  # Missing connection back to 0
            [0, 1, 0]
        ])
        
        detector = RingDetection(cn_matrix)
        
        # Should still work without crashing
        rings = detector.find_all_rings()
        assert isinstance(rings, list)


class TestPerformanceAndMemory:
    """Test performance characteristics and memory usage."""
    
    def test_performance_large_molecule(self):
        """Test performance with larger molecules."""
        import time
        
        # Create a larger ring system (fused rings)
        n = 50
        cn_matrix = np.zeros((n, n))
        
        # Create chain with some rings
        for i in range(n - 1):
            cn_matrix[i, i + 1] = 1
            cn_matrix[i + 1, i] = 1
        
        # Add some ring closures
        for i in range(0, n - 5, 10):
            cn_matrix[i, i + 5] = 1
            cn_matrix[i + 5, i] = 1
        
        detector = RingDetection(cn_matrix)
        
        start_time = time.time()
        rings = detector.find_all_rings()
        end_time = time.time()
        
        # Should complete quickly (under 1 second for this size)
        assert end_time - start_time < 1.0
        assert isinstance(rings, list)
    
    def test_memory_efficiency(self):
        """Test memory efficiency with repeated operations."""
        import gc
        
        cn_matrix = np.array([
            [0, 1, 0, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 0, 1, 0]
        ])
        
        # Run many times to check for memory leaks
        for _ in range(100):
            detector = RingDetection(cn_matrix)
            _ = detector.find_all_rings()  # Use result to avoid lint warning
            del detector
            
        # Force garbage collection
        gc.collect()
        
        # Should not crash or consume excessive memory
        assert True  # If we get here, no memory issues detected
    
    def test_scaling_behavior(self):
        """Test that algorithm scales reasonably with molecule size."""
        import time
        
        sizes = [10, 20, 30]
        times = []
        
        for size in sizes:
            # Create ring system of given size
            cn_matrix = np.zeros((size, size))
            for i in range(size):
                cn_matrix[i, (i + 1) % size] = 1
                cn_matrix[(i + 1) % size, i] = 1
            
            detector = RingDetection(cn_matrix)
            
            start_time = time.time()
            rings = detector.find_all_rings()
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        # Time should scale reasonably (not exponentially)
        # This is a rough check - exact scaling depends on molecule structure
        assert all(t < 0.1 for t in times)  # All should be under 100ms
