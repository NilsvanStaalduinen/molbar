import numpy as np
import networkx as nx

class Rings:

    def __init__(self) -> None:
        
        self.detect_rings()

        self.del_ring_variables()

    def del_ring_variables(self):

        del self.cycle_basis

    def detect_rings(self) -> list:
        """
        Detects all possible atomic rings in a molecular graph. Definition of ring: A shortest path from an initial ring atom back to itself with a minimum ring size of 3. 
        Note that rings with metall elements are not allowed. 

        Returns:
            list: list of list, representing a ring and the atoms in that ring with their indices. 
        """
        
        shorter_ring_basis  = []

        artificial_atoms = np.array(np.where(self.atoms == "X")).flatten()

        nx_graph_for_ring_detection = self.nx_graph.copy()

        for atom in artificial_atoms:

            nx_graph_for_ring_detection.remove_node(atom)
            
        self.cycle_basis = nx.cycle_basis(nx_graph_for_ring_detection)

        ring_atoms = list(set([atom for cycle in self.cycle_basis for atom in cycle]))

        atoms_smallest_ring_length = self.get_minimum_ring_size_per_atom(ring_atoms)

        for atom in ring_atoms:

            atoms_queue = self.set_up_queue(atom, ring_atoms)

            while len(atoms_queue) > 0:

                current_ring = atoms_queue[-1].copy()
                
                latest_atom = current_ring[-1]

                del atoms_queue[-1]

                for adjacent_atom in self.graph[latest_atom]:

                    if (adjacent_atom not in ring_atoms):

                        continue
                    
                    elif (adjacent_atom == atom) & (len(current_ring) > 2):

                        for new_ring_atom in current_ring:

                            if atoms_smallest_ring_length[new_ring_atom] > len(current_ring):

                                atoms_smallest_ring_length[new_ring_atom] = len(current_ring)

                        shorter_ring_basis.append(current_ring)

                    elif adjacent_atom in current_ring:

                        continue

                    if (len(current_ring) > atoms_smallest_ring_length[atom]):

                        continue

                    flexibility = np.sum([self.check_atom_in_multibond(atom) for atom in current_ring])/len(current_ring)

                    test = [self.check_atom_in_multibond(atom) for atom in current_ring]

                    if (len(current_ring) > 12) & (flexibility < 0.8):

                        continue
                    
                    expanded_ring = list(np.concatenate((current_ring, [adjacent_atom])))

                    if (sorted(expanded_ring) not in [sorted(x) for x in shorter_ring_basis]):

                        atoms_queue.append(expanded_ring)

        self.rings = self.get_ring_basis_with_smallest_rings(shorter_ring_basis, atoms_smallest_ring_length)
        

    def get_minimum_ring_size_per_atom(self, all_ring_atoms: list) -> dict:
        """
        Determines the smallest ring each ring atom is part of. 

        Args:
            all_ring_atoms (list): list of all atoms that are part of ring. 

        Returns:
            dict: dictionary containing the smallest ring size (value of dict) one atom (key of dict) is part of. 
        """        

        minimum_ring_size_per_atom = {key: 999999 for key in all_ring_atoms}

        for atom in all_ring_atoms:

            for ring in self.cycle_basis:

                if (atom in ring) & (len(ring) < minimum_ring_size_per_atom[atom]):

                    minimum_ring_size_per_atom[atom] = len(ring)

        return minimum_ring_size_per_atom


    def set_up_queue(self, vertex, all_ring_atoms: list) -> list:

        """
        Sets up the queue for a ring vertex to initiate ring detection.

        Returns:
            list: queue for a ring vertex to initiate ring detection.
        """        

        queue = []

        for adjacent_atom in self.graph[vertex]:

            if adjacent_atom in all_ring_atoms:

                queue.append([vertex, adjacent_atom])

        return queue

    def get_ring_basis_with_smallest_rings(self, basis: list, minimum_ring_sizes_per_atom: dict) -> list:
        """
        Removes redundant ring systems. Definition of a ring: The shortest path from an initial ring atom back to itself with a minimum ring size of 3. 

        Args:
            basis (list): _description_
            minimum_ring_sizes_per_atom (dict): _description_

        Returns:
            list: list of list, ring basis with smallest ring sizes. 
        """


        final_ring_basis = basis.copy()

        for ring in basis:

            should_be_removed = []

            for vertex in ring:

                if (len(ring) > minimum_ring_sizes_per_atom[vertex]):

                    should_be_removed.append(True)
                
                else:

                    should_be_removed.append(False)

            if (np.array(should_be_removed).all() == True):

                final_ring_basis.remove(ring)

        return final_ring_basis

    def check_atom_in_ring(self, atom):

        for ring in self.rings:

            if atom in ring:

                return True
        
        return False

    def number_of_atoms_in_ring(self, atom_list, ring):

        number = np.sum([atom in ring for atom in atom_list])

        return number


    def get_atoms_rings(self, atom):

        rings = []

        for i, ring in enumerate(self.rings):

            if atom in ring:

                rings.append(i)
        
        return rings


    def check_if_atoms_in_same_ring(self, atoms, rings):

        common_rings = []

        for ring in rings:

            if all([atom in ring for atom in atoms]):

                common_rings.append(ring)

        return min(common_rings, key=len)
    
    def get_bond_in_n_rings(self, bond):

        n_rings = 0

        for ring in self.rings:

            if all([atom in ring for atom in bond]):

                n_rings += 1

        return n_rings


    def check_adjacent_atoms_rings(self, adjacent_atoms, atom_rings):

        adjacent_ring_atoms = []

        adjacent_atoms_same_ring = False

        for ring in atom_rings:

            ring_atoms = [atom for atom in adjacent_atoms if atom in ring]
            
            adjacent_ring_atoms += ring_atoms

            if len(ring_atoms) == len(adjacent_atoms): 

                adjacent_atoms_same_ring = True

        return adjacent_atoms_same_ring, adjacent_ring_atoms


    def get_smallest_ring_of_atoms(self, atoms):

        rings_of_atoms = []

        for ring in self.rings:

            if all([True if atom in ring else False for atom in atoms]):

                rings_of_atoms.append(ring)

        min_len = len(min(rings_of_atoms, key=len))

        return [ring for ring in self.rings if len(ring) == min_len]
 


