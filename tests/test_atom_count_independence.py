"""
Test atom count independence of the get_chirality_index function.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.chirality.chirality_index import get_chirality_index

def test_atom_count_independence():
    """Test that chirality index is independent of the number of atoms."""
    
    print("=== TESTING ATOM COUNT INDEPENDENCE ===\n")
    
    # Base chiral molecule (5 atoms)
    base_geometry = np.array([
        [0.0, 0.0, 0.0],      # Central carbon
        [1.0, 0.0, 0.0],      # Substituent 1
        [0.0, 1.0, 0.0],      # Substituent 2
        [0.0, 0.0, 1.0],      # Substituent 3
        [0.3, 0.3, 0.4]       # Substituent 4 (creates chirality)
    ])
    base_priorities = np.array([6.0, 4.0, 3.0, 2.0, 1.0])
    
    print("1. Base molecule (5 atoms):")
    continuous_base = get_chirality_index(base_geometry, base_priorities)
    discrete_base = 1 if continuous_base > 0 else (-1 if continuous_base < 0 else 0)
    print(f"   Discrete: {discrete_base:2d}")
    print(f"   Continuous: {continuous_base:12.8e}")
    print()
    
    # Add more atoms at various distances to test atom count effect
    test_cases = []
    
    # Case 1: Add 5 more atoms nearby (10 atoms total)
    geometry_10 = np.vstack([
        base_geometry,
        np.array([
            [2.0, 0.0, 0.0],   # Additional atoms
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0]
        ])
    ])
    priorities_10 = np.concatenate([base_priorities, [5.0, 6.0, 7.0, 8.0, 9.0]])
    test_cases.append(("10 atoms (added 5 nearby)", geometry_10, priorities_10))
    
    # Case 2: Add 15 more atoms (20 atoms total)
    geometry_20 = np.vstack([
        geometry_10,
        np.random.RandomState(42).randn(10, 3) * 3.0 + 5.0  # Random atoms far away
    ])
    priorities_20 = np.concatenate([priorities_10, np.arange(10.0, 20.0)])
    test_cases.append(("20 atoms (added 10 random)", geometry_20, priorities_20))
    
    # Case 3: Add 30 more atoms (50 atoms total)
    geometry_50 = np.vstack([
        geometry_20,
        np.random.RandomState(123).randn(30, 3) * 5.0 + 10.0  # More random atoms
    ])
    priorities_50 = np.concatenate([priorities_20, np.arange(20.0, 50.0)])
    test_cases.append(("50 atoms (added 30 random)", geometry_50, priorities_50))
    
    # Case 4: Add many low-priority atoms (100 atoms total)
    geometry_100 = np.vstack([
        geometry_50,
        np.random.RandomState(456).randn(50, 3) * 2.0 + 15.0  # Many low-priority atoms
    ])
    priorities_100 = np.concatenate([priorities_50, np.ones(50) * 0.1])  # Very low priority
    test_cases.append(("100 atoms (added 50 low-priority)", geometry_100, priorities_100))
    
    # Test all cases
    results = []
    for description, geometry, priorities in test_cases:
        continuous = get_chirality_index(geometry, priorities)
        discrete = 1 if continuous > 0 else (-1 if continuous < 0 else 0)
        results.append((description, discrete, continuous))
        
        print(f"2. {description}:")
        print(f"   Discrete: {discrete:2d}")
        print(f"   Continuous: {continuous:12.8e}")
        print(f"   Ratio to base: {continuous/continuous_base:8.4f}")
        print()
    
    # Check consistency
    print("=== ATOM COUNT INDEPENDENCE ANALYSIS ===")
    all_continuous = [continuous_base] + [result[2] for result in results]
    all_discrete = [discrete_base] + [result[1] for result in results]
    
    print(f"Discrete values: {all_discrete}")
    print(f"All discrete same? {all(d == discrete_base for d in all_discrete)}")
    print()
    
    # Check relative differences in continuous values
    max_rel_diff = max(abs(c - continuous_base) / abs(continuous_base) for c in all_continuous[1:])
    print(f"Maximum relative difference in continuous values: {max_rel_diff:.2e}")
    
    if max_rel_diff < 1e-10:
        print("✅ EXCELLENT: Chirality index is perfectly atom-count independent!")
    elif max_rel_diff < 1e-6:
        print("✅ GOOD: Chirality index is highly atom-count independent (numerical precision)")
    elif max_rel_diff < 0.01:
        print("⚠️  WARNING: Small atom-count dependency detected")
    else:
        print("❌ PROBLEM: Significant atom-count dependency detected!")
    
    print()
    
    # Test with different priority distributions
    print("=== TESTING DIFFERENT PRIORITY SCHEMES ===")
    
    # Use the 20-atom case for priority distribution tests
    test_geometry = geometry_20
    
    priority_schemes = [
        ("Equal priorities", np.ones(20)),
        ("Linear priorities", np.arange(1, 21, dtype=float)),
        ("Exponential priorities", np.exp(np.arange(20))),
        ("Random priorities", np.random.RandomState(789).rand(20) * 10),
        ("Few high, many low", np.concatenate([np.array([100, 50, 25, 10, 5]), np.ones(15)]))
    ]
    
    for desc, priorities in priority_schemes:
        continuous = get_chirality_index(test_geometry, priorities)
        discrete = 1 if continuous > 0 else (-1 if continuous < 0 else 0)
        
        print(f"{desc:20s}: discrete={discrete:2d}, continuous={continuous:12.8e}")
    
    print()

def test_weighted_sums_scaling():
    """Test how chirality scales with atom count."""
    
    print("=== TESTING CHIRALITY SCALING WITH ATOM COUNT ===\n")
    
    # Base chiral structure
    base_chiral_part = np.array([
        [0.0, 0.0, 0.0],      # Central carbon
        [1.0, 0.0, 0.0],      # Substituent 1
        [0.0, 1.0, 0.0],      # Substituent 2  
        [0.0, 0.0, 1.0],      # Substituent 3
        [0.3, 0.3, 0.4]       # Substituent 4 (creates chirality)
    ])
    base_priorities = np.array([6.0, 4.0, 3.0, 2.0, 1.0])
    
    # Test with varying numbers of additional low-priority atoms
    atom_counts = []
    chiralities = []
    
    for n_additional in [0, 5, 10, 20, 50]:
        if n_additional == 0:
            geometry = base_chiral_part
            priorities = base_priorities
        else:
            # Add random atoms with very low priority
            additional_atoms = np.random.RandomState(42).randn(n_additional, 3) * 10.0
            additional_priorities = np.ones(n_additional) * 0.1  # Very low priority
            
            geometry = np.vstack([base_chiral_part, additional_atoms])
            priorities = np.concatenate([base_priorities, additional_priorities])
        
        chirality = get_chirality_index(geometry, priorities)
        
        print(f"n_atoms = {len(geometry):3d}: chirality = {chirality:12.8e}")
        
        atom_counts.append(len(geometry))
        chiralities.append(chirality)
    
    print()
    print("Analysis: Chirality should remain relatively stable as low-priority atoms are added")
    base_chirality = chiralities[0]
    for i, (count, chir) in enumerate(zip(atom_counts[1:], chiralities[1:])):
        ratio = chir / base_chirality if base_chirality != 0 else 0
        print(f"  {count} atoms: ratio to base = {ratio:.4f}")
    
    print()


if __name__ == "__main__":
    test_atom_count_independence()
    test_weighted_sums_scaling()
