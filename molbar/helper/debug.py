import json
import os
import numpy as np
from molbar.topography.unification import _get_angle_constraints, _get_dihedral_constraints

def write_debug(molbar, molgraph, debug_path):

    data = {}

    molgraph.set_nodes_visible(include_all=True)

    data["MolBar"] = molbar

    data["elements"] = {i+1: element for i, element in enumerate(molgraph.return_node_data(attribute="elements"))}

    data["priorities"] = {i+1: str(prio) for i, prio in enumerate(molgraph.return_node_data(attribute="priorities"))}

    data["vsepr_classes"] = {i+1: str(vsepr) for i, vsepr in enumerate(molgraph.return_node_data(attribute="vsepr_classes"))}
    
    data["adjacent_nodes"] = {i+1: [str(x) for x in list(np.where(row == 1)[0]+1)] for i, row in enumerate(molgraph.return_cn_matrix(include_all=True))}

    data["double_bonds"] = [[str(edge[0]+1), str(edge[1]+1)] for edge in molgraph.return_edges(attributes=["bo"], values=[2])]

    data["triple_bonds"] = [[str(edge[0]+1), str(edge[1]+1)] for edge in molgraph.return_edges(attributes=["bo"], values=[3])]

    all_cycle_ids = molgraph.return_edge_data(attribute="cycle_id", nodes_visible=True, include_all=False)

    edges = molgraph.return_visible_edges(nodes_visible=True)

    cycles = list(set([cycle_id for cycle_ids in all_cycle_ids if cycle_ids is not None for cycle_id in cycle_ids]))

    edges_in_cycles = [[edge for i, edge in enumerate(edges) if (all_cycle_ids[i] is not None) and (cycle in all_cycle_ids[i])] for cycle in cycles ]

    nodes_in_cycle = [set([node for edge in edges_in_cycle for node in edge]) for edges_in_cycle in edges_in_cycles]

    data["cycles"] = {i+1: [str(node+1) for node in cycle] for i, cycle in enumerate(nodes_in_cycle)}

    data["fragment_data"] = {fragment_id+1: debug_fragment(molgraph, fragment_id) for fragment_id in molgraph.fragments_data.keys()}

    with open(os.path.join(debug_path,"debug.json"), "w") as f:

        json.dump(data, f, indent=4)


def debug_fragment(molgraph, fragment_id):

    molgraph.set_nodes_visible(include_all=True)

    fragment_ids = molgraph.return_node_data(attribute="fragment_id")

    visible_nodes = molgraph.return_visible_nodes()

    fragment = [node for node in visible_nodes if fragment_ids[node] == fragment_id]

    fragment_data = molgraph.fragments_data[fragment_id] 

    adjacent_nodes = molgraph.return_adjacent_nodes(core_nodes=fragment)

    molgraph.set_nodes_visible(visible_nodes=fragment)

    all_angle_constraints = molgraph.return_node_data(attribute="angle_constraints")

    all_edge_dihedral_constraints = molgraph.return_edge_data(attribute="dihedral_constraints", nodes_visible=True)

    all_node_dihedral_constraints = molgraph.return_node_data(attribute="dihedral_constraints")

    visible_edges = molgraph.return_visible_edges(nodes_visible=True)

    molgraph.set_nodes_visible(visible_nodes=fragment+adjacent_nodes)

    visible_nodes = molgraph.return_visible_nodes()

    index_conversion = {node: index for index, node in enumerate(visible_nodes)}

    angles, ideal_angles = _get_angle_constraints(fragment, all_angle_constraints, index_conversion)

    angle_data = [{"nodes": [str(node+1) for node in angle], "value": value} for angle, value in zip(angles, ideal_angles)]

    dihedrals, ideal_dihedrals = _get_dihedral_constraints(visible_edges, visible_nodes, all_edge_dihedral_constraints, all_node_dihedral_constraints, index_conversion)

    dihedral_data = [{"nodes": [str(node+1) for node in dihedral], "value": value} for dihedral, value in zip(dihedrals, ideal_dihedrals)]

    bonds = [[index_conversion[bond[0]], index_conversion[bond[1]]] for bond in molgraph.return_visible_edges(nodes_visible=True)]

    ideal_bonds = molgraph.return_edge_data(attribute="dij", nodes_visible=True)

    bond_data = [{"nodes": [str(node+1) for node in bond], "value": value} for bond, value in zip(bonds, ideal_bonds)]

    fragment_data["bonds"] = bond_data

    fragment_data["angles"] = angle_data

    fragment_data["dihedrals"] = dihedral_data

    return fragment_data

    

    

    
