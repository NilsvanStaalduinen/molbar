import numpy as np
import os
import shutil
from molbar.molgraph.molgraph import MolGraph
from molbar.topography.geomopt import GeomOpt
from scipy.spatial.distance import cdist

def _get_angle_constraints(fragment, all_angle_constraints, index_conversion):

    angles = []

    ideal_angles = []

    for node, angle_constraints  in zip(fragment, all_angle_constraints):

        if angle_constraints is None:

            continue

        for angle in angle_constraints:

            angles.append([index_conversion[angle["nodes"][0]], index_conversion[node], index_conversion[angle["nodes"][1]]])

            ideal_angles.append(angle["angle"])

    return angles, ideal_angles

def _get_dihedral_constraints(visible_edges, visible_nodes, all_edge_dihedral_constraints, all_node_dihedral_constraints, index_conversion):

    dihedrals = []

    ideal_dihedrals = []

    for edge, dihedral_constraints in zip(visible_edges, all_edge_dihedral_constraints):
        
        if dihedral_constraints is None:

            continue

        for dihedral in dihedral_constraints:

            if edge[0] < edge[1]:
                 
                new_dihedral = [index_conversion[dihedral["nodes"][0]], index_conversion[edge[0]], index_conversion[edge[1]], index_conversion[dihedral["nodes"][1]]]

            else:
                 
                new_dihedral = [index_conversion[dihedral["nodes"][0]], index_conversion[edge[1]], index_conversion[edge[0]], index_conversion[dihedral["nodes"][1]]]

            dihedrals.append(new_dihedral)

            ideal_dihedrals.append(dihedral["dihedral"])

    for node, dihedral_constraints in zip(visible_nodes, all_node_dihedral_constraints):
            
            if dihedral_constraints is None:
    
                continue
    
            for dihedral in dihedral_constraints:
                 
                dihedrals.append([index_conversion[dihedral["nodes"][0]], index_conversion[node], index_conversion[dihedral["nodes"][1]], index_conversion[dihedral["nodes"][2]]])
    
                ideal_dihedrals.append(dihedral["angle"])

    return dihedrals, ideal_dihedrals


def _unify_fragment(molgraph, fragment_id, fragment, write_trj=False, debug_path="debug", mkdir_debug_path=False):

    molgraph.set_nodes_visible(include_all=True)

    adjacent_nodes = molgraph.return_adjacent_nodes(core_nodes=fragment)

    molgraph.set_nodes_visible(visible_nodes=fragment)

    core_nodes = molgraph.return_visible_nodes()

    all_angle_constraints = molgraph.return_node_data(attribute="angle_constraints")

    all_edge_dihedral_constraints = molgraph.return_edge_data(attribute="dihedral_constraints", nodes_visible=True)

    all_node_dihedral_constraints = molgraph.return_node_data(attribute="dihedral_constraints")

    #all_node_dihedral_constraints = [constraints if molgraph.nodes(data=True)[core_node].get("in_accepted_db") != True else [] for core_node, constraints in zip(core_nodes, molgraph.return_node_data(attribute="dihedral_constraints")) ]

    visible_edges = molgraph.return_visible_edges(nodes_visible=True)

    molgraph.set_nodes_visible(visible_nodes=fragment+adjacent_nodes)

    visible_nodes = molgraph.return_visible_nodes()

    index_conversion = {node: index for index, node in enumerate(visible_nodes)}

    angles, ideal_angles = _get_angle_constraints(fragment, all_angle_constraints, index_conversion)

    dihedrals, ideal_dihedrals = _get_dihedral_constraints(visible_edges, core_nodes, all_edge_dihedral_constraints, all_node_dihedral_constraints, index_conversion)

    bonds = [[index_conversion[bond[0]], index_conversion[bond[1]]] for bond in molgraph.return_visible_edges(nodes_visible=True)]

    ideal_bonds = molgraph.return_edge_data(attribute="dij", nodes_visible=True)

    visible_nodes = molgraph.return_visible_nodes()

    fragment_nodes_indices = [index_conversion[node] for node in visible_nodes]

    repulsion = [[i,j] for i in fragment_nodes_indices for j in fragment_nodes_indices if i > j]

    charges = [100.0]*len(repulsion)

    core_nodes = [core_node for core_node in core_nodes if len(molgraph.return_adjacent_nodes(core_nodes=core_node)) > 1]

    core_indices = [visible_nodes.index(node) for node in core_nodes]

    geomopt = GeomOpt(n_atoms=molgraph.return_n_atoms(), n_core=len(core_nodes), core_indices=core_indices, coordinates=molgraph.return_node_data(attribute="coordinates"), atoms=molgraph.return_node_data(attribute="elements"), masses= molgraph.return_node_data(attribute="priorities"), bonds=bonds, ideal_bonds=ideal_bonds, 
                angles=angles, ideal_angles=ideal_angles, dihedrals=dihedrals, ideal_dihedrals=ideal_dihedrals, repulsion=repulsion, charges=charges, 
                write_trj=write_trj, get_index=True, fragment_id=fragment_id, debug_path=debug_path)

    geomopt.optimize()

    rij = cdist(geomopt.optimized_geometry, geomopt.optimized_geometry)

    #rij = cdist(molgraph.return_node_data(attribute="coordinates"), molgraph.return_node_data(attribute="coordinates"))
    
    np.fill_diagonal(rij, 1)

    fragment_data = {"final_energy": geomopt.energy, "convergence": geomopt.convergence_type, "absconf_index": geomopt.absconf_index, "relconf_index": geomopt.relconf_index}

    #fragment_data = {"final_energy": 0.0, "convergence": True, "absconf_index": 0, "relconf_index": 0}

    return 1/rij, fragment_data, visible_nodes


def unify_fragments(molgraph: MolGraph, write_trj=False, debug_path="debug"):

    fragment_ids = molgraph.return_node_data(attribute="fragment_id")

    visible_nodes = molgraph.return_visible_nodes()

    n_atoms = molgraph.return_n_atoms()

    fragment_nodes = {fragment_id: [node for node in visible_nodes if fragment_ids[node] == fragment_id] for fragment_id in set(fragment_ids) if fragment_id is not None}

    distance_matrix = np.zeros((n_atoms, n_atoms))

    fragments_data = {}

    if write_trj:

            if os.path.isdir(debug_path):

                    shutil.rmtree(debug_path, ignore_errors=True)

            os.mkdir(debug_path) 

    for fragment_id, fragment in fragment_nodes.items():

        if (fragment_id == 0) and write_trj:

            mkdir = True

        else:

            mkdir = False

        fragment_distance_matrix, fragment_data, visible_nodes = _unify_fragment(molgraph, fragment_id, fragment, write_trj=write_trj, debug_path=debug_path, mkdir_debug_path=mkdir)

        distance_matrix[np.ix_(visible_nodes, visible_nodes)] = fragment_distance_matrix

        fragment_data["nodes"] = [str(node+1) for node in fragment]

        fragments_data[fragment_id] = fragment_data

    np.fill_diagonal(distance_matrix, 0)

    molgraph.unified_distance_matrix = distance_matrix

    molgraph.fragments_data = fragments_data

    return molgraph



        