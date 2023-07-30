
import numpy as np
from molbar.barcodes.spectrum import refine_spectrum
from collections import Counter
from importlib.metadata import version 
import networkx as nx
from molbar.helper.rank import Rank

def get_barcode(molgraph):

    """
    Calculates the barcode of a molecule.

    Args:
        molgraph (MolGraph): A MolGraph object.

    Returns:
        A list containing the barcode of the molecule.
    """

    molgraph.set_nodes_visible(include_all=True)

    elements = molgraph.return_node_data(attribute="elements")

    topology = " ".join([str(eps) for eps in get_topology_barcode(molgraph)])

    heavy_atom_topology = " ".join([str(eps) for eps in get_heavy_atom_topology_barcode(molgraph)])

    topography = " ".join([str(eps) for eps in get_topography_barcode(molgraph)])

    absconfiguration = " ".join([str(eps) for eps in get_absconf_barcode(molgraph)])

    element_counts = Counter(elements).items()
    # Sort the elements by their count
    sorted_elements = sort_element_counts(element_counts)
    # Create the molecular formula
    molecular_formula = ''.join(f'{element}{count}' if count > 1 else element for element, count in sorted_elements)
    # Create the topography barcode

    mb_version = version('molbar')

    return f"MolBar | {mb_version} | {molecular_formula} | {topology} | {heavy_atom_topology} | {topography} | {absconfiguration} "

def get_topobar(molgraph):

    """
    Calculates the barcode of a molecule.

    Args:
        molgraph (MolGraph): A MolGraph object.

    Returns:
        A list containing the barcode of the molecule.
    """

    molgraph.set_nodes_visible(include_all=True)

    elements = molgraph.return_node_data(attribute="elements")

    topology = " ".join([str(eps) for eps in get_topology_barcode(molgraph)])

    heavy_atom_topology = " ".join([str(eps) for eps in get_heavy_atom_topology_barcode(molgraph)])

    element_counts = Counter(elements).items()
    # Sort the elements by their count
    sorted_elements = sort_element_counts(element_counts)
    # Create the molecular formula
    molecular_formula = ''.join(f'{element}{count}' if count > 1 else element for element, count in sorted_elements)
    # Create the topography barcode
    mb_version = version('molrhine')

    return f"TopoBar | {mb_version} | {molecular_formula} | {topology} | {heavy_atom_topology}"


def get_topology_barcode(molgraph):

    molgraph.set_nodes_visible(include_all=True)

    n_atoms = molgraph.return_n_atoms()

    adjacency_matrix = molgraph.return_cn_matrix()

    atomic_numbers = molgraph.return_node_data(attribute="atomic_numbers")

    degrees = molgraph.get_degree()

    return calculate_barcode(n_atoms, adjacency_matrix, atomic_numbers, degrees)


def get_heavy_atom_topology_barcode(molgraph):

    elements = molgraph.return_node_data(attribute="elements")

    heavy_atom_indices = [i for i, element in enumerate(elements) if element != "H"]

    molgraph.set_nodes_visible(visible_nodes=heavy_atom_indices)

    n_atoms = molgraph.return_n_atoms(include_all=False)

    adjacency_matrix = molgraph.return_cn_matrix(include_all=False)

    atomic_numbers = molgraph.return_node_data(attribute="atomic_numbers")

    degrees = molgraph.get_degree(include_all=False)

    return calculate_barcode(n_atoms, adjacency_matrix, atomic_numbers, degrees)

def get_topography_barcode(molgraph):

    molgraph.set_nodes_visible(include_all=True)

    n_atoms = molgraph.return_n_atoms()

    distance_matrix = molgraph.unified_distance_matrix

    atomic_numbers = molgraph.return_node_data(attribute="atomic_numbers")

    degrees = molgraph.get_degree()

    return calculate_barcode(n_atoms, distance_matrix, atomic_numbers, degrees)

def get_absconf_barcode(molgraph):

    molgraph.set_nodes_visible(include_all=True)

    fragment_ids = list(molgraph.fragments_data.keys())

    visible_nodes = molgraph.return_visible_nodes()

    fragment_id_per_node = molgraph.return_node_data(attribute="fragment_id")

    priorities = molgraph.return_node_data(attribute="priorities")

    fragments = {fragment_id: [node for node in visible_nodes if fragment_id_per_node[node] == fragment_id] for fragment_id in fragment_ids}

    adjacent_nodes = {id: molgraph.return_adjacent_nodes(core_nodes=fragment) for id, fragment in fragments.items()}

    if len(fragment_ids) == 0:

        return []

    fragments_priorities = {id: sorted([priorities[visible_nodes.index(node)] for node in fragment], reverse=True) for id, fragment in fragments.items()}

    merged_fragment_priorities = _get_fragment_priorities(fragments_priorities)

    fragment_graph = nx.Graph()

    fragment_graph.add_nodes_from(list(fragments.keys()))

    n_fragments = len(fragments)

    for ith_id, ith_fragment in fragments.items():

        for jth_id in fragments.keys():

            if jth_id > ith_id:

                if len(set(ith_fragment).intersection(set(adjacent_nodes[jth_id]))) > 0:

                    fragment_graph.add_edge(ith_id, jth_id)

    abs_conf_indices = {fragment_id: molgraph.fragments_data[fragment_id]["absconf_index"] for fragment_id in fragments.keys()}

    fragment_distance_matrix = nx.floyd_warshall_numpy(fragment_graph, nodelist=list(abs_conf_indices.keys()))

    np.fill_diagonal(fragment_distance_matrix, 1)

    abs_conf_indices_list = np.array([abs_conf_indices[fragment_id] for fragment_id in abs_conf_indices.keys()])

    merged_fragment_priorities_list = np.array([merged_fragment_priorities[fragment_id] for fragment_id in abs_conf_indices.keys()])

    return calculate_absconf_barcode(n_fragments, 1/fragment_distance_matrix, abs_conf_indices_list, merged_fragment_priorities_list)

    
def _get_fragment_priorities(priorities) -> list:
    """
    Determines priorities of fragments.

    Returns:
        list: Priorities of fragments.
    """

    ids = list(priorities.keys())

    priorities = list(priorities.values())

    # Find the maximum number of atoms in any fragment
    max_number_of_atoms_in_fragment = 0

    for j in range(len(priorities)):
        max_number_of_atoms_in_fragment = max(max_number_of_atoms_in_fragment, len(priorities[j]))

    # Create a list of filler values to pad the fragment priorities to the same length
    filler = [0] * max_number_of_atoms_in_fragment

    # Pad the priorities of atoms in each fragment and calculate the fragment priorities
    equalized_priorities_of_atoms_in_fragments = [
        sublist[:max_number_of_atoms_in_fragment] + filler[len(sublist):] for sublist in priorities]
    
    return {id: prio for id, prio in zip(ids, Rank(equalized_priorities_of_atoms_in_fragments).priorities)}


def calculate_barcode(n_atoms, matrix, nuclear_charges, degrees) -> np.ndarray:

    """
    Calculates the adjacency spectrum of a molecule.

    Args:
        cn_matrix (np.ndarray): A matrix representing the coordination numbers of each pair of atoms.
        charges (list): A list of the charges for each atom in the molecule.
        cn (list): A list of the coordination numbers for each atom in the molecule.

    Returns:
        An array containing the adjacency spectrum of the molecule, rounded to one decimal place and
        multiplied by 10 and converted to integers.
    """

    # Calculate the matrix diagonal values
    matrix_diagonal = (degrees+1)*nuclear_charges

    #print(":::::::::::::")
    #for eps in np.linalg.eigvalsh(matrix):

    #    print(eps)

    # Create the diagonal barcode matrix
    diagonal_barcode_matrix = np.diag(matrix_diagonal)

    # Create the off-diagonal barcode matrix
    off_diagonal_barcode_matrix = np.zeros((n_atoms, n_atoms))
    off_diagonal_barcode_matrix[:, :] = matrix_diagonal
    off_diagonal_barcode_matrix = 0.5 * (off_diagonal_barcode_matrix + off_diagonal_barcode_matrix.transpose())

    # Create the barcode matrix
    barcode_matrix = off_diagonal_barcode_matrix * matrix + diagonal_barcode_matrix

    # Calculate the eigenvalues of the barcode matrix and round them to one decimal point

    spectrum = np.linalg.eigvalsh(barcode_matrix)*10

    spectrum = np.round(refine_spectrum(spectrum)).astype(int)

    return spectrum

def calculate_absconf_barcode(n_fragments, matrix, abs_conf_indices, priorities):
        
    barcode_matrix = np.zeros((n_fragments, n_fragments))

    matrix_diagonal = abs_conf_indices * priorities

    atomic_matrix = np.zeros((n_fragments, n_fragments))

    atomic_matrix[:, :] =  matrix_diagonal

    atomic_matrix = 0.5 * (atomic_matrix + atomic_matrix.transpose())

    np.fill_diagonal(atomic_matrix, matrix_diagonal)

    barcode_matrix = matrix * atomic_matrix

    spectrum = np.linalg.eigvalsh(barcode_matrix)*10

    spectrum = np.round(refine_spectrum(spectrum)).astype(int)

    return spectrum


def sort_element_counts(element_counts):
    # Sort the element_counts list by the first element, which is the element symbol
    element_counts_sorted = sorted(element_counts, key=lambda x: x[0])

    # Move the tuple with the "H" element symbol to the end of the list
    for i in range(len(element_counts_sorted)):
        if element_counts_sorted[i][0] == "H":
            element_counts_sorted.append(element_counts_sorted.pop(i))
            break

    return element_counts_sorted