"""Tests for the priority-based symmetry/chirality API in `molbar.utils.symcheck`."""

import numpy as np
import pytest

from molbar.utils.symcheck import (
    _is_chiral_schoenflies,
    _map_priorities_to_symbols,
    determine_potential_chirality,
)


def test_is_chiral_schoenflies_positive_cases():
    assert _is_chiral_schoenflies("C1") is True
    assert _is_chiral_schoenflies("C2") is True
    assert _is_chiral_schoenflies("D3") is True
    assert _is_chiral_schoenflies("T") is True
    assert _is_chiral_schoenflies("O") is True
    assert _is_chiral_schoenflies("I") is True


def test_is_chiral_schoenflies_negative_cases():
    assert _is_chiral_schoenflies("Cs") is False
    assert _is_chiral_schoenflies("Ci") is False
    assert _is_chiral_schoenflies("S4") is False
    assert _is_chiral_schoenflies("C2v") is False
    assert _is_chiral_schoenflies("D2h") is False
    assert _is_chiral_schoenflies("Td") is False


def test_map_priorities_to_symbols_preserves_priority_classes():
    priorities = [10, 10, 20, 5]
    symbols = _map_priorities_to_symbols(priorities)

    assert len(symbols) == len(priorities)
    assert symbols[0] == symbols[1]
    assert symbols[0] != symbols[2]
    assert symbols[2] != symbols[3]


def test_map_priorities_to_symbols_more_than_118_unique_still_returns_labels():
    priorities = list(range(1, 130))
    symbols = _map_priorities_to_symbols(priorities)

    assert len(symbols) == len(priorities)
    assert all(isinstance(sym, str) and len(sym) > 0 for sym in symbols)


def test_determine_potential_chirality_raises_on_length_mismatch():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    priorities = [1]

    with pytest.raises(ValueError):
        determine_potential_chirality(coords, priorities)


def test_determine_potential_chirality_achiral_tetrahedral_with_equal_substituents():
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ]
    )
    priorities = [6, 1, 1, 1, 1]

    is_chiral, sch = determine_potential_chirality(coords, priorities)

    assert sch == "Td"
    assert is_chiral is False


def test_determine_potential_chirality_chiral_with_distinct_substituent_priorities():
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ]
    )
    priorities = [6, 1, 2, 3, 4]

    is_chiral, sch = determine_potential_chirality(coords, priorities)

    assert sch == "C1"
    assert is_chiral is True