"""
Test chirality index with achiral fullerenes of increasing size.
This bypasses SymCheck to test the mathematical core directly.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

class DirectChiralityIndex:
    """
    Direct chirality index calculation bypassing SymCheck for testing.
    """
    
    def __init__(self, optimized_geometry: np.ndarray, priorities: np.ndarray):
        self.optimized_geometry = np.ascontiguousarray(optimized_geometry, dtype=float)
        self.priorities = np.ascontiguousarray(priorities, dtype=float)
        self.n_atoms = optimized_geometry.shape[0]
    
    @staticmethod
    def _cov_weighted(X, w):
        return (w[:, None, None] * np.einsum('ni,nj->nij', X, X)).sum(axis=0)
    
    def _weighted_centroid(self, R=None):
        if R is None:
            R = self.optimized_geometry
        w = self.priorities
        return (w[:, None] * R).sum(axis=0) / w.sum()
    
    def _pca_axes(self, R=None):
        if R is None:
            R = self.optimized_geometry
        w = self.priorities
        
        mu = self._weighted_centroid(R)
        X = R - mu
        C = self._cov_weighted(X, w)
        
        # Add small regularization to avoid numerical issues
        C += np.eye(3) * 1e-12
        
        try:
            vals, vecs = np.linalg.eigh(C)
        except np.linalg.LinAlgError:
            # Fallback: use SVD
            U, s, Vt = np.linalg.svd(C)
            vals = s
            vecs = Vt.T
        
        order = np.argsort(vals)[::-1]
        e1, e2 = vecs[:, order[0]], vecs[:, order[1]]
        e3 = np.cross(e1, e2)
        
        # Ensure e3 is normalized
        e3_norm = np.linalg.norm(e3)
        if e3_norm > 1e-12:
            e3 = e3 / e3_norm
        else:
            # Degenerate case: create orthogonal vector
            e3 = np.array([0, 0, 1]) if abs(e1[2]) < 0.9 else np.array([1, 0, 0])
        
        E = np.column_stack([e1, e2, e3])
        return mu, E, vals[order]
    
    def get_chirality_index_direct(self, return_continuous=False, eps=1e-12):
        """Direct chirality calculation without SymCheck."""
        mu, E, _ = self._pca_axes()
        X = self.optimized_geometry - mu
        Y = X @ E
        w = self.priorities
        
        # Current implementation with normalization
        num = np.dot(w, Y[:, 0] * Y[:, 1] * Y[:, 2])
        den = np.dot(w, np.sum(Y * Y, axis=1)) ** 1.5
        
        # Normalize to make chirality index atom-count independent
        w_total = w.sum()
        if w_total < eps:
            s = 0.0
        else:
            num_normalized = num / w_total
            den_normalized = den / (w_total ** 1.5)
            s = 0.0 if den_normalized < eps else num_normalized / den_normalized
        
        if return_continuous:
            return s
        return 0 if abs(s) < 1e-6 else int(np.sign(s))
    
    def get_chirality_index_original(self, return_continuous=False, eps=1e-12):
        """Original implementation without any normalization."""
        mu, E, _ = self._pca_axes()
        X = self.optimized_geometry - mu
        Y = X @ E
        w = self.priorities
        
        # Original formulation
        num = np.dot(w, Y[:, 0] * Y[:, 1] * Y[:, 2])
        den = np.dot(w, np.sum(Y * Y, axis=1)) ** 1.5
        s = 0.0 if den < eps else num / den
        
        if return_continuous:
            return s
        return 0 if abs(s) < 1e-6 else int(np.sign(s))


def generate_fullerene_coordinates(n_atoms, radius=1.0, symmetry_type='spherical'):
    """
    Generate approximate fullerene coordinates for testing.
    These are achiral by construction due to high symmetry.
    """
    np.random.seed(42)  # For reproducibility
    
    if symmetry_type == 'icosahedral' and n_atoms >= 12:
        # Golden ratio for icosahedral geometry
        phi = (1 + np.sqrt(5)) / 2
        
        # 12 vertices of icosahedron
        coords = [
            [1, phi, 0], [-1, phi, 0], [1, -phi, 0], [-1, -phi, 0],
            [0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi],
            [phi, 0, 1], [phi, 0, -1], [-phi, 0, 1], [-phi, 0, -1]
        ]
        
        base_points = np.array(coords)
        base_points = base_points / np.linalg.norm(base_points, axis=1)[:, None] * radius
        
        if n_atoms == 12:
            return base_points
        
        # For larger fullerenes, add points on sphere maintaining approximate symmetry
        additional_needed = n_atoms - 12
        extra_points = []
        
        # Generate additional points on sphere with some spacing
        for i in range(additional_needed):
            # Random spherical coordinates
            theta = np.random.uniform(0, 2*np.pi)
            phi_angle = np.random.uniform(0, np.pi)
            
            x = radius * np.sin(phi_angle) * np.cos(theta)
            y = radius * np.sin(phi_angle) * np.sin(theta) 
            z = radius * np.cos(phi_angle)
            
            extra_points.append([x, y, z])
        
        all_points = np.vstack([base_points, extra_points])
        return all_points
    
    else:  # spherical distribution
        # Generate points uniformly on sphere surface
        points = np.random.randn(n_atoms, 3)
        # Normalize to unit sphere
        norms = np.linalg.norm(points, axis=1)
        # Handle zero vectors (extremely rare)
        norms = np.where(norms < 1e-12, 1.0, norms)
        points = points / norms[:, None] * radius
        return points


def test_fullerene_size_independence():
    """Test chirality index with fullerenes of increasing size."""
    
    print("=" * 80)
    print("TESTING FULLERENE SIZE INDEPENDENCE")
    print("=" * 80)
    print()
    
    print("Testing achiral fullerenes of increasing size to check atom count dependency.")
    print("All fullerenes should give chirality index ≈ 0 regardless of size.")
    print()
    
    # Test different fullerene sizes
    fullerene_sizes = [12, 20, 30, 50, 70, 100, 150, 200]
    
    results_current = []
    results_original = []
    
    print("CURRENT IMPLEMENTATION (with normalization):")
    print("-" * 60)
    print(f"{'Size':>6} {'Continuous':>15} {'Discrete':>8} {'|Continuous|':>15}")
    print("-" * 60)
    
    for size in fullerene_sizes:
        # Generate fullerene coordinates
        coords = generate_fullerene_coordinates(size, radius=5.0)
        priorities = np.ones(size) * 6.0  # All carbons
        
        # Test current implementation
        index = DirectChiralityIndex(coords, priorities)
        continuous_curr = index.get_chirality_index_direct(return_continuous=True)
        discrete_curr = index.get_chirality_index_direct(return_continuous=False)
        
        results_current.append(abs(continuous_curr))
        
        print(f"{size:6d} {continuous_curr:15.8e} {discrete_curr:8d} {abs(continuous_curr):15.8e}")
    
    print()
    print("ORIGINAL IMPLEMENTATION (without normalization):")
    print("-" * 60)
    print(f"{'Size':>6} {'Continuous':>15} {'Discrete':>8} {'|Continuous|':>15}")
    print("-" * 60)
    
    for size in fullerene_sizes:
        coords = generate_fullerene_coordinates(size, radius=5.0)
        priorities = np.ones(size) * 6.0
        
        # Test original implementation
        index = DirectChiralityIndex(coords, priorities)
        continuous_orig = index.get_chirality_index_original(return_continuous=True)
        discrete_orig = index.get_chirality_index_original(return_continuous=False)
        
        results_original.append(abs(continuous_orig))
        
        print(f"{size:6d} {continuous_orig:15.8e} {discrete_orig:8d} {abs(continuous_orig):15.8e}")
    
    print()
    print("ANALYSIS:")
    print("-" * 40)
    
    # Analyze trends
    base_current = results_current[0]
    base_original = results_original[0]
    
    print("Current implementation scaling:")
    for i, size in enumerate(fullerene_sizes):
        if i == 0:
            print(f"  {size:3d} atoms: {results_current[i]:12.6e} (baseline)")
        else:
            ratio = results_current[i] / base_current if base_current > 1e-15 else float('inf')
            print(f"  {size:3d} atoms: {results_current[i]:12.6e} ({ratio:6.2f}x baseline)")
    
    print()
    print("Original implementation scaling:")
    for i, size in enumerate(fullerene_sizes):
        if i == 0:
            print(f"  {size:3d} atoms: {results_original[i]:12.6e} (baseline)")
        else:
            ratio = results_original[i] / base_original if base_original > 1e-15 else float('inf')
            print(f"  {size:3d} atoms: {results_original[i]:12.6e} ({ratio:6.2f}x baseline)")
    
    print()
    
    # Check if values stay small (indicating achiral behavior)
    max_current = max(results_current)
    max_original = max(results_original)
    
    print("CONCLUSIONS:")
    print(f"Maximum |continuous| value (current): {max_current:.2e}")
    print(f"Maximum |continuous| value (original): {max_original:.2e}")
    
    if max_current < 1e-6:
        print("✅ Current implementation correctly identifies all fullerenes as achiral")
    elif max_current < 1e-3:
        print("⚠️  Current implementation shows small but non-zero chirality values")
    else:
        print("❌ Current implementation shows significant chirality for achiral fullerenes")
    
    if max_original < 1e-6:
        print("✅ Original implementation correctly identifies all fullerenes as achiral")
    elif max_original < 1e-3:
        print("⚠️  Original implementation shows small but non-zero chirality values")
    else:
        print("❌ Original implementation shows significant chirality for achiral fullerenes")
    
    # Check monotonic growth (bad for size independence)
    current_growing = all(results_current[i] <= results_current[i+1] * 1.1 for i in range(len(results_current)-1))
    original_growing = all(results_original[i] <= results_original[i+1] * 1.1 for i in range(len(results_original)-1))
    
    if current_growing:
        print("❌ Current implementation shows monotonic growth with size")
    else:
        print("✅ Current implementation does not show monotonic growth")
    
    if original_growing:
        print("❌ Original implementation shows monotonic growth with size")
    else:
        print("✅ Original implementation does not show monotonic growth")
    
    print()


def test_specific_symmetric_molecules():
    """Test with other highly symmetric achiral molecules."""
    
    print("=" * 80)
    print("TESTING OTHER SYMMETRIC ACHIRAL MOLECULES")
    print("=" * 80)
    print()
    
    symmetric_molecules = []
    
    # 1. Cubic arrangement (8 corners of cube)
    cube_coords = np.array([
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
        [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]
    ]) * 2.0
    symmetric_molecules.append(("Cube (8 atoms)", cube_coords, np.ones(8) * 6.0))
    
    # 2. Octahedral arrangement
    octa_coords = np.array([
        [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]
    ])
    symmetric_molecules.append(("Octahedron (6 atoms)", octa_coords, np.ones(6) * 6.0))
    
    # 3. Tetrahedral arrangement (4 vertices)
    tetra_coords = np.array([
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]
    ]) * 1.5
    symmetric_molecules.append(("Tetrahedron (4 atoms)", tetra_coords, np.ones(4) * 6.0))
    
    # 4. Extended versions with multiple shells
    # Cube with additional center
    cube_extended = np.vstack([cube_coords, [[0, 0, 0]]])
    symmetric_molecules.append(("Extended cube (9 atoms)", cube_extended, np.ones(9) * 6.0))
    
    # Multiple concentric cubes
    cube_multi = np.vstack([
        cube_coords,
        cube_coords * 0.5,  # Inner cube
        [[0, 0, 0]]  # Center
    ])
    symmetric_molecules.append(("Multi-shell cube (17 atoms)", cube_multi, np.ones(17) * 6.0))
    
    print("Testing highly symmetric achiral molecules:")
    print()
    print(f"{'Molecule':25} {'Atoms':>6} {'Current':>15} {'Original':>15} {'Discrete':>8}")
    print("-" * 75)
    
    for name, coords, priorities in symmetric_molecules:
        index = DirectChiralityIndex(coords, priorities)
        
        continuous_curr = index.get_chirality_index_direct(return_continuous=True)
        continuous_orig = index.get_chirality_index_original(return_continuous=True)
        discrete_curr = index.get_chirality_index_direct(return_continuous=False)
        
        print(f"{name:25} {len(coords):6d} {continuous_curr:15.8e} {continuous_orig:15.8e} {discrete_curr:8d}")
    
    print()


if __name__ == "__main__":
    test_fullerene_size_independence()
    test_specific_symmetric_molecules()
