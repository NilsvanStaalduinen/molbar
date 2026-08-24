"""
Advanced chirality index with core-focused approach.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from molbar.utils.symcheck import determine_potential_chirality

class CoreFocusedChiralityIndex:
    """
    Atom-count independent chirality index that focuses on high-priority atoms.
    """

    def __init__(self, optimized_geometry: np.ndarray, priorities: np.ndarray, 
                 core_threshold: float = 0.1):
        R = np.asarray(optimized_geometry, dtype=float)
        w = np.asarray(priorities, dtype=float)

        if R.ndim != 2 or R.shape[1] != 3:
            raise ValueError(f"Geometry must be (n_atoms, 3), got {R.shape}")
        if R.shape[0] != w.shape[0]:
            raise ValueError("Geometry and priorities must have the same length")
        if np.any(w < 0):
            raise ValueError("Priorities must be nonnegative")

        self.optimized_geometry = np.ascontiguousarray(R)
        self.priorities = np.ascontiguousarray(w)
        self.n_atoms = R.shape[0]
        self.core_threshold = core_threshold
        self.can_be_chiral = None

    def _identify_core_atoms(self):
        """Identify core atoms with high relative priorities."""
        w_max = self.priorities.max()
        if w_max < 1e-12:
            return np.arange(len(self.priorities))  # All atoms if no clear priorities
        
        # Atoms with priority above threshold fraction of maximum
        core_mask = self.priorities >= (self.core_threshold * w_max)
        core_indices = np.where(core_mask)[0]
        
        # Ensure we have at least 3 atoms for meaningful chirality
        if len(core_indices) < 3:
            # Fall back to top-N atoms
            n_core = min(max(3, len(core_indices)), len(self.priorities))
            core_indices = np.argsort(self.priorities)[-n_core:]
        
        return core_indices

    def get_core_focused_chirality_index(self, return_continuous=False, eps=1e-12):
        """
        Chirality index focused on core atoms to reduce atom count dependency.
        """
        if self.can_be_chiral is None:
            _ = self._check_chiral()

        if self.can_be_chiral is False:
            return 0 if not return_continuous else 0.0

        # Identify core atoms
        core_indices = self._identify_core_atoms()
        core_geometry = self.optimized_geometry[core_indices]
        core_priorities = self.priorities[core_indices]
        
        # Weighted centroid of core atoms
        w_core = core_priorities
        mu_core = (w_core[:, None] * core_geometry).sum(axis=0) / w_core.sum()
        
        # PCA on core atoms only
        X_core = core_geometry - mu_core
        C_core = (w_core[:, None, None] * np.einsum('ni,nj->nij', X_core, X_core)).sum(axis=0)
        
        vals, vecs = np.linalg.eigh(C_core)
        order = np.argsort(vals)[::-1]
        e1, e2 = vecs[:, order[0]], vecs[:, order[1]]
        e3 = np.cross(e1, e2)
        E_core = np.column_stack([e1, e2, e3])
        
        # Project ALL atoms onto core-defined axes
        X_all = self.optimized_geometry - mu_core
        Y_all = X_all @ E_core
        w_all = self.priorities
        
        # Calculate chirality using all atoms but core-defined coordinate system
        num = np.dot(w_all, Y_all[:, 0] * Y_all[:, 1] * Y_all[:, 2])
        den = np.dot(w_all, np.sum(Y_all * Y_all, axis=1)) ** 1.5
        
        # Normalize by core atom weights to reduce dependency
        w_core_total = w_core.sum()
        if w_core_total < eps or den < eps:
            s = 0.0
        else:
            # Use core-based normalization
            s = (num / w_core_total) / (den / (w_core_total ** 1.5))
        
        if return_continuous:
            return s
        return 0 if abs(s) < 1e-6 else int(np.sign(s))

    def _check_chiral(self) -> bool:
        """Use symcheck point-group pre-filtering."""
        can_be_chiral, _ = determine_potential_chirality(
            self.optimized_geometry,
            priorities=self.priorities,
        )
        if not can_be_chiral:
            self.can_be_chiral = False
            return False

        w = self.priorities
        mu = (w[:, None] * self.optimized_geometry).sum(axis=0) / w.sum()
        R_aligned = self.optimized_geometry - mu
        w = self.priorities
        mu = (w[:, None] * R_aligned).sum(axis=0) / w.sum()
        X = R_aligned - mu
        X_inv = -X

        Rot, _ = Rotation.align_vectors(X, X_inv)
        X_inv_rot = Rot.apply(X_inv)

        rg2 = np.dot(w, np.sum(X * X, axis=1)) / w.sum()
        rg = np.sqrt(max(rg2, 1e-12))
        rmsd = np.sqrt(np.mean(np.sum((X - X_inv_rot) ** 2, axis=1))) / rg

        self.can_be_chiral = rmsd >= 0.02
        return self.can_be_chiral

def test_core_focused_approach():
    """Test the core-focused chirality index."""
    
    print("=== TESTING CORE-FOCUSED CHIRALITY INDEX ===\n")
    
    # Base chiral molecule (CHFClBr)
    base_geometry = np.array([
        [0.0, 0.0, 0.0],      # Central carbon
        [1.0, 0.0, 0.0],      # H
        [0.0, 1.5, 0.0],      # F  
        [0.0, 0.0, 1.8],      # Cl
        [-1.9, 0.0, 0.0]      # Br
    ])
    base_priorities = np.array([6.0, 1.0, 9.0, 17.0, 35.0])
    
    print("1. Base chiral molecule (CHFClBr):")
    index_base = CoreFocusedChiralityIndex(base_geometry, base_priorities)
    continuous_base = index_base.get_core_focused_chirality_index(return_continuous=True)
    discrete_base = index_base.get_core_focused_chirality_index(return_continuous=False)
    print(f"   Discrete: {discrete_base:2d}")
    print(f"   Continuous: {continuous_base:12.8e}")
    core_indices = index_base._identify_core_atoms()
    print(f"   Core atoms: {core_indices} (priorities: {base_priorities[core_indices]})")
    print()
    
    # Add many low-priority atoms at various distances
    test_cases = []
    
    for n_extra in [10, 20, 50]:
        for dist in [5.0, 15.0]:
            np.random.seed(42)
            extra_atoms = np.random.randn(n_extra, 3) * 2.0 + np.array([dist, 0, 0])
            extra_priorities = np.ones(n_extra) * 0.01  # Very low priority
            
            geometry = np.vstack([base_geometry, extra_atoms])
            priorities = np.concatenate([base_priorities, extra_priorities])
            
            test_cases.append((f"Distance {dist:4.1f}Å, +{n_extra:2d} atoms", geometry, priorities))
    
    # Add high-priority atoms
    high_priority_atoms = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    high_priorities = np.array([50.0, 60.0])
    geometry_high = np.vstack([base_geometry, high_priority_atoms])
    priorities_high = np.concatenate([base_priorities, high_priorities])
    test_cases.append(("+ 2 high priority atoms", geometry_high, priorities_high))
    
    # Test all cases
    for desc, geometry, priorities in test_cases:
        index = CoreFocusedChiralityIndex(geometry, priorities)
        continuous = index.get_core_focused_chirality_index(return_continuous=True)
        discrete = index.get_core_focused_chirality_index(return_continuous=False)
        core_indices = index._identify_core_atoms()
        
        rel_diff = abs(continuous - continuous_base) / abs(continuous_base) if continuous_base != 0 else abs(continuous)
        
        print(f"2. {desc}:")
        print(f"   Discrete: {discrete:2d}")
        print(f"   Continuous: {continuous:12.8e}")
        print(f"   Rel. diff: {rel_diff:8.2e}")
        print(f"   Core atoms: {len(core_indices)}/{len(priorities)} (max priority: {priorities[core_indices].max():.1f})")
        print()

if __name__ == "__main__":
    test_core_focused_approach()
