"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import numpy as np

# term type -> (number of atoms, key holding the target value, user supplies degrees)
_LAYOUT = {
    "bonds": (2, "distance", False),
    "angles": (3, "angle", True),
    "dihedrals": (4, "dihedral", True),
}


def _key(nodes):
    """
    Direction-independent key for a term: (i,j) == (j,i), (i,j,k) == (k,j,i), etc.
    """
    nodes = tuple(int(atom) for atom in nodes)
    return min(nodes, nodes[::-1])


def _merge(constraints, terms, term_type, n_atoms):
    """
    Override matching terms in-place and append the new ones.

    Args:
        constraints: Constraint dicts as built by the _define_* functions
        terms: User-supplied term dicts, or None
        term_type: One of "bonds", "angles", "dihedrals"
        n_atoms: Number of atoms, for bounds checking

    Returns:
        Tuple of (n_overridden, n_added)
    """
    if not terms:
        return 0, 0

    n_expected, value_key, in_degrees = _LAYOUT[term_type]
    positions = {_key(c["nodes"]): i for i, c in enumerate(constraints)}
    n_overridden = n_added = 0

    for term in terms:
        if not isinstance(term, dict) or not {"atoms", value_key} <= set(term):
            raise ValueError(
                f"custom_{term_type} entries need an 'atoms' and a '{value_key}' key: {term}"
            )
        atoms = np.array([int(atom) for atom in term["atoms"]])
        if len(atoms) != n_expected or len(set(atoms.tolist())) != n_expected:
            raise ValueError(
                f"custom_{term_type} entries need {n_expected} distinct atoms: {term}"
            )
        if atoms.min() < 0 or atoms.max() >= n_atoms:
            raise ValueError(
                f"atom index out of range in custom_{term_type} entry, "
                f"expected 0-indexed values in [0, {n_atoms - 1}]: {term}"
            )

        value = float(term[value_key])
        if in_degrees:
            value *= np.pi / 180.0  # constraints are stored in radians
        elif value <= 0.0:
            raise ValueError(f"bond distance must be positive: {term}")

        key = _key(atoms)
        if key in positions:
            constraints[positions[key]][value_key] = value
            n_overridden += 1
        else:
            positions[key] = len(constraints)
            constraints.append({"nodes": atoms, value_key: value})
            n_added += 1

    return n_overridden, n_added


def _apply_custom_terms(mol, custom_bonds=None, custom_angles=None, custom_dihedrals=None):
    """
    Apply user-defined terms on top of the derived MolBar force field.

    A term whose atoms match a derived one replaces its target value, a term for
    atoms without an existing entry is added, and everything else is left alone.
    Call this after the _define_*_constraints functions so user values win.

    Args:
        mol (Molecule): Molecule with populated bond/angle/dihedral constraints
        custom_bonds: [{"atoms": [i, j], "distance": r0}, ...] in Angstrom
        custom_angles: [{"atoms": [i, j, k], "angle": a0}, ...] in degrees
        custom_dihedrals: [{"atoms": [i, j, k, l], "dihedral": d0}, ...] in degrees

    Returns:
        Dictionary mapping term type to (n_overridden, n_added)
    """
    return {
        "bonds": _merge(mol.bond_constraints, custom_bonds, "bonds", mol.n_atoms),
        "angles": _merge(mol.angle_constraints, custom_angles, "angles", mol.n_atoms),
        "dihedrals": _merge(
            mol.dihedral_constraints, custom_dihedrals, "dihedrals", mol.n_atoms
        ),
    }
