"""
Comprehensive tests for the FragmentCounter utility.

This module provides extensive testing for molecular fragment counting functionality,
including graph theory algorithms, file parsing, and error handling.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from molbar.utils.fragcount import FragmentCounter, find_connected_components


class TestFragmentCounterInitialization:
    """Test FragmentCounter initialization and basic properties."""
    
    def test_init_default(self):
        """Test default initialization."""
        counter = FragmentCounter()
        assert counter.verbose is False
        assert counter._adjacency_matrix is None
        assert counter._components is None
        assert counter._molecular_data is None
    
    def test_init_verbose(self):
        """Test initialization with verbose enabled."""
        counter = FragmentCounter(verbose=True)
        assert counter.verbose is True
        assert counter._adjacency_matrix is None
        assert counter._components is None
        assert counter._molecular_data is None
    
    def test_reset(self):
        """Test reset functionality."""
        counter = FragmentCounter()
        # Set some dummy data
        counter._molecular_data = {"elements": ["C", "H"]}
        counter._adjacency_matrix = np.array([[0, 1], [1, 0]])
        counter._components = [{0, 1}]
        
        # Reset and verify
        counter.reset()
        assert counter._adjacency_matrix is None
        assert counter._components is None
        assert counter._molecular_data is None


class TestDataLoading:
    """Test data loading functionality."""
    
    @patch('molbar.utils.fragcount.get_molbar_from_file')
    @patch('molbar.utils.fragcount.Path.exists')
    def test_load_from_file_success(self, mock_exists, mock_get_molbar):
        """Test successful file loading."""
        mock_exists.return_value = True
        mock_get_molbar.return_value = ("molbar_data", {
            "molecular_properties": {
                "elements": {1: "C", 2: "C", 3: "H", 4: "H", 5: "H", 6: "H"}
            },
            "topological_analysis": {
                "bonds": [[1, 2], [1, 3], [1, 4], [2, 5], [2, 6]]
            }
        })
        
        counter = FragmentCounter()
        counter.load_from_file("test.xyz")
        
        assert counter._molecular_data is not None
        elements = counter._molecular_data["molecular_properties"]["elements"]
        assert len(elements) == 6
        mock_get_molbar.assert_called_once_with("test.xyz", return_data=True, mode="topo")
    
    @patch('molbar.utils.fragcount.Path.exists')
    def test_load_from_file_not_found(self, mock_exists):
        """Test file not found error."""
        mock_exists.return_value = False
        
        counter = FragmentCounter()
        with pytest.raises(FileNotFoundError, match="File not found"):
            counter.load_from_file("nonexistent.xyz")
    
    @patch('molbar.utils.fragcount.get_molbar_from_file')
    @patch('molbar.utils.fragcount.Path.exists')
    def test_load_from_file_processing_error(self, mock_exists, mock_get_molbar):
        """Test file processing error."""
        mock_exists.return_value = True
        mock_get_molbar.side_effect = Exception("Parsing failed")
        
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="Failed to load molecular data"):
            counter.load_from_file("bad_file.xyz")
    
    def test_load_from_data_success(self):
        """Test successful data loading from dictionary."""
        data = {
            "elements": ["C", "H", "H", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [1, 4], [1, 5]]
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        
        assert counter._molecular_data is not None
        assert counter._molecular_data["elements"] == data["elements"]
    
    def test_load_from_data_missing_elements(self):
        """Test error when elements key is missing."""
        data = {"topological_analysis": {"bonds": [[1, 2]]}}
        
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="Missing 'elements' data"):
            counter.load_from_data(data)
    
    def test_load_from_data_verbose(self, capsys):
        """Test verbose output during data loading."""
        data = {"elements": ["C", "H"]}
        
        counter = FragmentCounter(verbose=True)
        counter.load_from_data(data)
        
        captured = capsys.readouterr()
        assert "Loaded 2 atoms from data" in captured.out


class TestAdjacencyMatrixBuilding:
    """Test adjacency matrix construction."""
    
    def test_build_adjacency_matrix_no_data(self):
        """Test error when no data is loaded."""
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="No molecular data loaded"):
            counter._build_adjacency_matrix()
    
    def test_build_adjacency_matrix_no_atoms(self):
        """Test error when no atoms are present."""
        counter = FragmentCounter()
        counter._molecular_data = {"elements": []}
        
        with pytest.raises(ValueError, match="No atoms found"):
            counter._build_adjacency_matrix()
    
    def test_build_adjacency_matrix_simple_molecule(self):
        """Test building matrix for a simple molecule."""
        data = {
            "elements": ["C", "H", "H"],
            "single_bonds": [[1, 2], [1, 3]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        matrix = counter._build_adjacency_matrix()
        
        expected = np.array([
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 0]
        ])
        
        np.testing.assert_array_equal(matrix, expected)
    
    def test_build_adjacency_matrix_multiple_bond_types(self):
        """Test building matrix with different bond types."""
        data = {
            "elements": ["C", "C", "O", "H"],
            "single_bonds": [[1, 4]],
            "double_bonds": [[1, 2]],
            "triple_bonds": [[2, 3]]
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        matrix = counter._build_adjacency_matrix()
        
        # All bond types should create adjacency of 1.0
        assert matrix[0, 3] == 1.0  # single bond
        assert matrix[0, 1] == 1.0  # double bond
        assert matrix[1, 2] == 1.0  # triple bond
        
        # Check symmetry
        assert matrix[3, 0] == 1.0
        assert matrix[1, 0] == 1.0
        assert matrix[2, 1] == 1.0
    
    def test_build_adjacency_matrix_invalid_bonds(self, capsys):
        """Test handling of invalid bond indices."""
        data = {
            "elements": ["C", "H"],
            "single_bonds": [[1, 2], [1, 5]],  # Bond to non-existent atom 5
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter(verbose=True)
        counter.load_from_data(data)
        matrix = counter._build_adjacency_matrix()
        
        # Should only have valid bonds
        assert matrix[0, 1] == 1.0
        assert matrix[1, 0] == 1.0
        
        # Check warning was printed
        captured = capsys.readouterr()
        assert "Warning: Invalid bond indices" in captured.out
    
    def test_build_adjacency_matrix_malformed_bonds(self):
        """Test handling of malformed bond data."""
        data = {
            "elements": ["C", "H", "H"],
            "single_bonds": [[1], [1, 2, 3]],  # Malformed bonds
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        matrix = counter._build_adjacency_matrix()
        
        # Should result in zero matrix due to malformed bonds
        expected = np.zeros((3, 3))
        np.testing.assert_array_equal(matrix, expected)


class TestConnectedComponents:
    """Test connected components detection."""
    
    def test_find_connected_components_empty_matrix(self):
        """Test finding components in empty matrix."""
        counter = FragmentCounter()
        components = counter._find_connected_components(np.array([]).reshape(0, 0))
        assert components == []
    
    def test_find_connected_components_single_atom(self):
        """Test single isolated atom."""
        matrix = np.array([[0]])
        counter = FragmentCounter()
        components = counter._find_connected_components(matrix)
        
        assert len(components) == 1
        assert components[0] == {0}
    
    def test_find_connected_components_two_connected(self):
        """Test two connected atoms."""
        matrix = np.array([
            [0, 1],
            [1, 0]
        ])
        counter = FragmentCounter()
        components = counter._find_connected_components(matrix)
        
        assert len(components) == 1
        assert components[0] == {0, 1}
    
    def test_find_connected_components_two_disconnected(self):
        """Test two disconnected atoms."""
        matrix = np.array([
            [0, 0],
            [0, 0]
        ])
        counter = FragmentCounter()
        components = counter._find_connected_components(matrix)
        
        assert len(components) == 2
        assert {0} in components
        assert {1} in components
    
    def test_find_connected_components_complex_molecule(self):
        """Test complex molecule with multiple fragments."""
        # Matrix representing two separate fragments: 0-1-2 and 3-4
        matrix = np.array([
            [0, 1, 0, 0, 0],  # 0 connected to 1
            [1, 0, 1, 0, 0],  # 1 connected to 0 and 2
            [0, 1, 0, 0, 0],  # 2 connected to 1
            [0, 0, 0, 0, 1],  # 3 connected to 4
            [0, 0, 0, 1, 0]   # 4 connected to 3
        ])
        
        counter = FragmentCounter()
        components = counter._find_connected_components(matrix)
        
        assert len(components) == 2
        assert {0, 1, 2} in components
        assert {3, 4} in components
    
    def test_find_connected_components_no_adjacency_matrix(self):
        """Test error when no adjacency matrix is available."""
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="No adjacency matrix available"):
            counter._find_connected_components()


class TestFragmentCounting:
    """Test main fragment counting functionality."""
    
    def test_count_fragments_no_data(self):
        """Test error when no data is loaded."""
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="No molecular data loaded"):
            counter.count_fragments()
    
    def test_count_fragments_single_molecule(self):
        """Test counting fragments in single connected molecule."""
        data = {
            "elements": ["C", "H", "H", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [1, 4], [1, 5]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
    
    def test_count_fragments_multiple_molecules(self):
        """Test counting fragments with multiple disconnected molecules."""
        data = {
            "elements": ["C", "H", "H", "O", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [4, 5], [4, 6]],  # CH2 and OH2
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 2
    
    def test_count_fragments_isolated_atoms(self):
        """Test counting with isolated atoms."""
        data = {
            "elements": ["He", "Ne", "Ar"],
            "single_bonds": [],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 3
    
    def test_count_fragments_verbose(self, capsys):
        """Test verbose output during fragment counting."""
        data = {
            "elements": ["C", "H", "O", "H"],
            "single_bonds": [[1, 2], [3, 4]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter(verbose=True)
        counter.load_from_data(data)
        counter.count_fragments()
        
        captured = capsys.readouterr()
        assert "Found 2 molecular fragments" in captured.out
        assert "Fragment 1" in captured.out
        assert "Fragment 2" in captured.out


class TestFragmentDetails:
    """Test detailed fragment information retrieval."""
    
    def test_get_fragment_details_not_analyzed(self):
        """Test error when fragments haven't been analyzed."""
        counter = FragmentCounter()
        with pytest.raises(ValueError, match="Fragments not analyzed yet"):
            counter.get_fragment_details()
    
    def test_get_fragment_details_no_data(self):
        """Test error when no molecular data is loaded."""
        counter = FragmentCounter()
        counter._components = [{0, 1}]  # Fake components
        
        with pytest.raises(ValueError, match="No molecular data loaded"):
            counter.get_fragment_details()
    
    def test_get_fragment_details_single_fragment(self):
        """Test detailed information for single fragment."""
        data = {
            "elements": ["C", "H", "H", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [1, 4], [1, 5]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        counter.count_fragments()
        details = counter.get_fragment_details()
        
        assert len(details) == 1
        fragment = details[0]
        assert fragment['fragment_id'] == 1
        assert fragment['atom_count'] == 5
        assert fragment['atom_indices'] == [0, 1, 2, 3, 4]
        assert fragment['elements'] == ["C", "H", "H", "H", "H"]
        assert fragment['element_counts'] == {"C": 1, "H": 4}
    
    def test_get_fragment_details_multiple_fragments(self):
        """Test detailed information for multiple fragments."""
        data = {
            "elements": ["C", "H", "H", "O", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [4, 5], [4, 6]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        counter.count_fragments()
        details = counter.get_fragment_details()
        
        assert len(details) == 2
        
        # Check first fragment (CH2)
        frag1 = next(f for f in details if len(f['atom_indices']) == 3)
        assert frag1['atom_count'] == 3
        assert frag1['element_counts']['C'] == 1
        assert frag1['element_counts']['H'] == 2
        
        # Check second fragment (OH2)
        frag2 = next(f for f in details if len(f['atom_indices']) == 3 and 'O' in f['element_counts'])
        assert frag2['atom_count'] == 3
        assert frag2['element_counts']['O'] == 1
        assert frag2['element_counts']['H'] == 2


class TestUtilityMethods:
    """Test utility and helper methods."""
    
    def test_count_elements(self):
        """Test element counting helper."""
        counter = FragmentCounter()
        counts = counter._count_elements(["C", "H", "H", "O", "H"])
        
        expected = {"C": 1, "H": 3, "O": 1}
        assert counts == expected
    
    def test_count_elements_empty(self):
        """Test element counting with empty list."""
        counter = FragmentCounter()
        counts = counter._count_elements([])
        assert counts == {}
    
    def test_get_adjacency_matrix_none(self):
        """Test getting adjacency matrix when none exists."""
        counter = FragmentCounter()
        matrix = counter.get_adjacency_matrix()
        assert matrix is None
    
    def test_get_adjacency_matrix_copy(self):
        """Test that adjacency matrix returns a copy."""
        data = {
            "elements": ["C", "H"],
            "single_bonds": [[1, 2]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        counter._build_adjacency_matrix()
        
        matrix1 = counter.get_adjacency_matrix()
        matrix2 = counter.get_adjacency_matrix()
        
        assert matrix1 is not matrix2  # Different objects
        np.testing.assert_array_equal(matrix1, matrix2)  # Same content


class TestStandaloneFunctions:
    """Test standalone utility functions."""
    
    def test_find_connected_components_function(self):
        """Test standalone connected components function."""
        matrix = np.array([
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 0]
        ])
        
        components = find_connected_components(matrix)
        assert len(components) == 2
        assert {0, 1} in components
        assert {2} in components
    
    def test_find_connected_components_invalid_input(self):
        """Test error handling for invalid adjacency matrix."""
        with pytest.raises(ValueError, match="must be a numpy array"):
            find_connected_components([[0, 1], [1, 0]])
        
        with pytest.raises(ValueError, match="must be 2-dimensional"):
            find_connected_components(np.array([1, 2, 3]))
        
        with pytest.raises(ValueError, match="must be square"):
            find_connected_components(np.array([[0, 1, 0], [1, 0, 1]]))


class TestCommandLineInterface:
    """Test command-line interface functionality."""
    
    @patch('molbar.utils.fragcount.FragmentCounter')
    @patch('sys.argv', ['fragcount', 'test.xyz'])
    def test_main_basic(self, mock_counter_class):
        """Test basic command-line usage."""
        from molbar.utils.fragcount import main
        
        # Setup mock
        mock_counter = Mock()
        mock_counter.count_fragments.return_value = 2
        mock_counter_class.return_value = mock_counter
        
        # Capture output
        with patch('builtins.print') as mock_print:
            main()
        
        # Verify calls
        mock_counter_class.assert_called_once_with(verbose=False)
        mock_counter.load_from_file.assert_called_once_with('test.xyz')
        mock_counter.count_fragments.assert_called_once()
        mock_print.assert_called_once_with(2)
    
    @patch('molbar.utils.fragcount.FragmentCounter')
    @patch('sys.argv', ['fragcount', '--verbose', 'test.xyz'])
    def test_main_verbose(self, mock_counter_class):
        """Test command-line usage with verbose flag."""
        from molbar.utils.fragcount import main
        
        # Setup mock
        mock_counter = Mock()
        mock_counter.count_fragments.return_value = 1
        mock_counter_class.return_value = mock_counter
        
        # Capture output
        with patch('builtins.print') as mock_print:
            main()
        
        # Verify verbose was set
        mock_counter_class.assert_called_once_with(verbose=True)
        mock_print.assert_called_once_with(1)
    
    @patch('molbar.utils.fragcount.FragmentCounter')
    @patch('sys.argv', ['fragcount', '--details', 'test.xyz'])
    def test_main_details(self, mock_counter_class):
        """Test command-line usage with details flag."""
        from molbar.utils.fragcount import main
        
        # Setup mock
        mock_counter = Mock()
        mock_counter.count_fragments.return_value = 2
        mock_counter.get_fragment_details.return_value = [
            {'fragment_id': 1, 'atom_count': 3, 'element_counts': {'C': 1, 'H': 2}},
            {'fragment_id': 2, 'atom_count': 2, 'element_counts': {'O': 1, 'H': 1}}
        ]
        mock_counter_class.return_value = mock_counter
        
        with patch('builtins.print') as mock_print:
            main()
        
        # Check that detailed output was printed
        mock_counter.get_fragment_details.assert_called_once()
        # Should print multiple lines for details
        assert mock_print.call_count > 1
    
    @patch('molbar.utils.fragcount.FragmentCounter')
    @patch('sys.argv', ['fragcount', 'nonexistent.xyz'])
    @patch('sys.exit')
    def test_main_file_not_found(self, mock_exit, mock_counter_class):
        """Test command-line error handling for missing file."""
        from molbar.utils.fragcount import main
        
        # Setup mock to raise FileNotFoundError
        mock_counter = Mock()
        mock_counter.load_from_file.side_effect = FileNotFoundError("File not found: nonexistent.xyz")
        mock_counter_class.return_value = mock_counter
        
        with patch('builtins.print') as mock_print:
            main()
        
        # Check error handling
        mock_exit.assert_called_once_with(1)
        # Should print error message
        error_calls = [call for call in mock_print.call_args_list if 'Error:' in str(call)]
        assert len(error_calls) > 0
    
    @patch('molbar.utils.fragcount.FragmentCounter')
    @patch('sys.argv', ['fragcount', 'test.xyz'])
    @patch('sys.exit')
    def test_main_processing_error(self, mock_exit, mock_counter_class):
        """Test command-line error handling for processing errors."""
        from molbar.utils.fragcount import main
        
        # Setup mock to raise ValueError
        mock_counter = Mock()
        mock_counter.count_fragments.side_effect = ValueError("Invalid molecular data")
        mock_counter_class.return_value = mock_counter
        
        with patch('builtins.print'):
            main()
        
        # Check error handling
        mock_exit.assert_called_once_with(1)


class TestIntegrationScenarios:
    """Test realistic molecular scenarios."""
    
    def test_methane_molecule(self):
        """Test fragment counting for methane."""
        data = {
            "elements": ["C", "H", "H", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [1, 4], [1, 5]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert len(details) == 1
        assert details[0]['element_counts'] == {"C": 1, "H": 4}
    
    def test_water_and_methane_mixture(self):
        """Test fragment counting for water + methane mixture."""
        data = {
            "elements": ["O", "H", "H", "C", "H", "H", "H", "H"],
            "single_bonds": [[1, 2], [1, 3], [4, 5], [4, 6], [4, 7], [4, 8]],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 2
        
        details = counter.get_fragment_details()
        
        # Find water fragment (O + 2H)
        water = next(f for f in details if 'O' in f['element_counts'])
        assert water['element_counts'] == {"O": 1, "H": 2}
        
        # Find methane fragment (C + 4H)
        methane = next(f for f in details if 'C' in f['element_counts'])
        assert methane['element_counts'] == {"C": 1, "H": 4}
    
    def test_ethylene_molecule(self):
        """Test fragment counting for ethylene with double bond."""
        data = {
            "elements": ["C", "C", "H", "H", "H", "H"],
            "single_bonds": [[1, 3], [1, 4], [2, 5], [2, 6]],
            "double_bonds": [[1, 2]],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert len(details) == 1
        assert details[0]['element_counts'] == {"C": 2, "H": 4}
    
    def test_acetylene_molecule(self):
        """Test fragment counting for acetylene with triple bond."""
        data = {
            "elements": ["C", "C", "H", "H"],
            "single_bonds": [[1, 3], [2, 4]],
            "double_bonds": [],
            "triple_bonds": [[1, 2]]
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert len(details) == 1
        assert details[0]['element_counts'] == {"C": 2, "H": 2}
    
    def test_noble_gas_cluster(self):
        """Test fragment counting for isolated noble gas atoms."""
        data = {
            "elements": ["He", "Ne", "Ar", "Kr"],
            "single_bonds": [],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 4
        
        details = counter.get_fragment_details()
        assert len(details) == 4
        for fragment in details:
            assert fragment['atom_count'] == 1
    
    def test_benzene_molecule(self):
        """Test fragment counting for benzene ring."""
        data = {
            "elements": ["C"] * 6 + ["H"] * 6,
            "single_bonds": [
                # Ring C-C bonds (alternating with double bonds)
                [1, 2], [3, 4], [5, 6],
                # C-H bonds
                [1, 7], [2, 8], [3, 9], [4, 10], [5, 11], [6, 12]
            ],
            "double_bonds": [[2, 3], [4, 5], [6, 1]],  # Aromatic double bonds
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert len(details) == 1
        assert details[0]['element_counts'] == {"C": 6, "H": 6}


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_molecular_data(self):
        """Test handling of empty molecular data."""
        data = {
            "elements": [],
            "single_bonds": [],
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        
        with pytest.raises(ValueError, match="No atoms found"):
            counter.count_fragments()
    
    def test_bonds_without_atoms(self):
        """Test handling of bonds referencing non-existent atoms."""
        data = {
            "elements": ["C"],
            "single_bonds": [[1, 2], [2, 3]],  # Atoms 2, 3 don't exist
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter(verbose=False)  # Suppress warnings
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        # Should have 1 isolated carbon atom
        assert n_fragments == 1
    
    def test_large_molecule_performance(self):
        """Test performance with larger molecules."""
        n_atoms = 100
        data = {
            "elements": ["C"] * n_atoms,
            "single_bonds": [[i, i+1] for i in range(1, n_atoms)],  # Linear chain
            "double_bonds": [],
            "triple_bonds": []
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert len(details) == 1
        assert details[0]['atom_count'] == n_atoms
    
    def test_mixed_bond_connectivity(self):
        """Test complex connectivity with mixed bond types."""
        data = {
            "elements": ["C", "C", "C", "O", "H", "H"],
            "single_bonds": [[1, 5], [3, 4], [4, 6]],  # C-H, C-O, O-H
            "double_bonds": [[1, 2]],  # C=C
            "triple_bonds": [[2, 3]],  # C≡C
            # Creates: H-C=C≡C-O-H
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1  # All connected through various bond types


class TestNewDataFormat:
    """Test specifically for the new nested data format."""
    
    def test_new_format_load_from_data(self):
        """Test loading data in new nested format."""
        data = {
            "molecular_properties": {
                "elements": {1: "C", 2: "H", 3: "H", 4: "H", 5: "H"}
            },
            "topological_analysis": {
                "bonds": [[1, 2], [1, 3], [1, 4], [1, 5]]
            }
        }
        
        counter = FragmentCounter()
        counter.load_from_data(data)
        n_fragments = counter.count_fragments()
        
        assert n_fragments == 1
        
        details = counter.get_fragment_details()
        assert details[0]['element_counts'] == {"C": 1, "H": 4}
    
    def test_mixed_format_compatibility(self):
        """Test that both old and new formats work."""
        # Test old format
        old_data = {
            "elements": ["C", "H"],
            "single_bonds": [[1, 2]]
        }
        
        counter = FragmentCounter()
        counter.load_from_data(old_data)
        old_fragments = counter.count_fragments()
        
        # Test new format  
        new_data = {
            "molecular_properties": {
                "elements": {1: "C", 2: "H"}
            },
            "topological_analysis": {
                "bonds": [[1, 2]]
            }
        }
        
        counter = FragmentCounter()
        counter.load_from_data(new_data)
        new_fragments = counter.count_fragments()
        
        # Both should give same result
        assert old_fragments == new_fragments == 1

