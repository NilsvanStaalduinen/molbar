"""
Better test for atom count independence by isolating chiral core.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from molbar.chirality.chirality_index import get_chirality_index

def test_isolated_chiral_core():
    """Test atom count independence with isolated chiral core and distant atoms."""
    
    print("=== TESTING ISOLATED CHIRAL CORE ===\n")
    
    # Fixed chiral core (tetrahedral carbon)
    chiral_core = np.array([
        [0.0, 0.0, 0.0],      # Central carbon
        [1.0, 0.0, 0.0],      # H
        [0.0, 1.5, 0.0],      # F  
        [0.0, 0.0, 1.8],      # Cl
        [-1.9, 0.0, 0.0]      # Br
    ])
    core_priorities = np.array([6.0, 1.0, 9.0, 17.0, 35.0])  # C, H, F, Cl, Br
    
    print("1. Base chiral molecule (CHFClBr):")
    continuous_base = get_chirality_index(chiral_core, core_priorities)
    discrete_base = 1 if continuous_base > 0 else (-1 if continuous_base < 0 else 0)
    print(f"   Discrete: {discrete_base:2d}")
    print(f"   Continuous: {continuous_base:12.8e}")
    print()
    
    # Test with atoms at increasing distances
    distances = [10.0, 20.0, 50.0]
    atom_counts = [5, 10, 20]
    
    for dist in distances:
        for n_extra in atom_counts:
            # Add atoms far from the chiral core
            np.random.seed(42)  # For reproducibility
            extra_atoms = np.random.randn(n_extra, 3) * 2.0
            extra_atoms += np.array([dist, 0, 0])  # Move them far away
            
            # Give them low priorities so they don't dominate
            extra_priorities = np.ones(n_extra) * 0.01
            
            # Combine with chiral core
            geometry = np.vstack([chiral_core, extra_atoms])
            priorities = np.concatenate([core_priorities, extra_priorities])
            
            chirality = get_chirality_index(geometry, priorities)
            continuous = chirality
            discrete = 1 if continuous > 0 else (-1 if continuous < 0 else 0)
            
            rel_diff = abs(continuous - continuous_base) / abs(continuous_base)
            
            print(f"2. Distance {dist:4.1f}Å, +{n_extra:2d} atoms:")
            print(f"   Discrete: {discrete:2d}")
            print(f"   Continuous: {continuous:12.8e}")
            print(f"   Rel. diff: {rel_diff:8.2e}")
            print()

def test_priority_weighted_approach():
    """Test a priority-weighted normalization approach."""
    
    print("=== TESTING PRIORITY-WEIGHTED NORMALIZATION ===\n")
    
    # Base chiral molecule
    base_geometry = np.array([
        [0.0, 0.0, 0.0],      # Central carbon
        [1.0, 0.0, 0.0],      # H
        [0.0, 1.5, 0.0],      # F  
        [0.0, 0.0, 1.8],      # Cl
        [-1.9, 0.0, 0.0]      # Br
    ])
    base_priorities = np.array([6.0, 1.0, 9.0, 17.0, 35.0])
    
    # Test different scenarios
    scenarios = []
    
    # 1. Base molecule
    scenarios.append(("Base (5 atoms)", base_geometry, base_priorities))
    
    # 2. Add high-priority atoms
    geom_high = np.vstack([base_geometry, [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]])
    prio_high = np.concatenate([base_priorities, [50.0, 60.0]])  # High priority
    scenarios.append(("+ 2 high priority", geom_high, prio_high))
    
    # 3. Add many low-priority atoms
    np.random.seed(123)
    extra_low = np.random.randn(20, 3) * 5.0 + 15.0
    geom_low = np.vstack([base_geometry, extra_low])
    prio_low = np.concatenate([base_priorities, np.ones(20) * 0.1])
    scenarios.append(("+ 20 low priority", geom_low, prio_low))
    
    # 4. Add mixed priority atoms
    extra_mixed = np.random.randn(10, 3) * 3.0 + 8.0
    geom_mixed = np.vstack([base_geometry, extra_mixed])
    prio_mixed = np.concatenate([base_priorities, np.random.rand(10) * 20])
    scenarios.append(("+ 10 mixed priority", geom_mixed, prio_mixed))
    
    results = []
    
    for desc, geometry, priorities in scenarios:
        chirality = get_chirality_index(geometry, priorities)
        continuous = chirality
        discrete = 1 if continuous > 0 else (-1 if continuous < 0 else 0)
        
        # Calculate effective contribution metrics
        w_sum = priorities.sum()
        w_max = priorities.max()
        w_eff = len(priorities)  # Number of atoms
        
        results.append({
            'desc': desc,
            'n_atoms': len(priorities),
            'continuous': continuous,
            'discrete': discrete,
            'w_sum': w_sum,
            'w_max': w_max,
            'w_eff': w_eff
        })
        
        print(f"{desc:20s}: discrete={discrete:2d}, continuous={continuous:12.8e}")
        print(f"{'':20s}  n_atoms={w_eff:3d}, w_sum={w_sum:6.1f}, w_max={w_max:4.1f}")
        print()
    
    # Analyze relative differences
    base_continuous = results[0]['continuous']
    print("Relative differences from base:")
    for result in results[1:]:
        rel_diff = abs(result['continuous'] - base_continuous) / abs(base_continuous)
        print(f"{result['desc']:20s}: {rel_diff:8.2e}")
    print()

if __name__ == "__main__":
    test_isolated_chiral_core()
    test_priority_weighted_approach()
