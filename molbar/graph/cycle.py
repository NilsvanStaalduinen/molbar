import numpy as np
import networkx as nx
from collections import defaultdict

class Cycles:

    def detect_cycles(self):
        """
        Detect all cycles in a graph.

        This method finds an arbitrary cycle basis in a graph using networkx, and on that basis tries to find the smallest ring to which each atom belongs.

        Parameters:
        -----------
        None

        Returns:
        --------
        None
        """
        # initialize shorter ring basis
        self.shorter_ring_basis  = []

        # detect cycle basis
        self.cycle_basis = nx.cycle_basis(self.nx_graph)

        # get all atoms that are part of rings
        self.ring_atoms = self.get_ring_atoms()

        # get the size of the smallest ring each ring atom is part of 
        self.smallest_ring_size_per_atom = self.get_minimum_ring_size_per_atom()

        self.double_bond_atoms = set(atom for bond in self.double_bonds for atom in bond)

        # find the smallest ring for each ring atom, updates self.smallest_ring_size_per_atom if smaller ring is found.
        for atom in self.ring_atoms:

            self.find_smallest_ring_for_atom(atom)

        # determine all unique rings from the set of smallest rings for each ring atom 
        self.rings = self.get_ring_basis_with_smallest_rings()

        del self.cycle_basis

        del self.smallest_ring_size_per_atom

        del self.shorter_ring_basis

    def find_smallest_ring_for_atom(self, atom):
        """
        Find the smallest ring for a given atom.
        """

        # Get all adjacent atoms of atom that are part of a ring
        # Shape of [tuple([atom, adjacent_atom1]), tuple([atom, adjacent_atom2]), ....]
        atoms_queue = set(map(tuple, self.set_up_queue(atom)))

        # Use a set to store the shorter rings for faster lookups
        shorter_ring_basis = set()

        # Loop over all adjacent atoms of atom that are part of a ring
        while atoms_queue:

            # Starting point for a new ring is the last "path" for a ring in the queue
            current_ring = list(atoms_queue.pop())
            
            # Get the last added atom in the current ring
            latest_atom = current_ring[-1]

            #For each adjacent atom in latest graph, create a new path, with that atom added to the current ring 

            for adjacent_atom in self.graph[latest_atom]:
                
                # If the adjacent atom is the starting atom (aka ring was found, path lead back to starting atom), and the current ring is longer than 2 atoms ("no short circuit")
                # Update for each atom of that ring the smallest ring size it is part of, if the current ring is smaller than the previous smallest ring size
                # Add the current ring to the set of shorter ring basis 
                if (adjacent_atom == atom) & (len(current_ring) > 2):
                    for new_ring_atom in current_ring:
                        if self.smallest_ring_size_per_atom[new_ring_atom] > len(current_ring):
                            self.smallest_ring_size_per_atom[new_ring_atom] = len(current_ring)
                    if tuple(sorted(current_ring)) not in [tuple(sorted(ring)) for ring in shorter_ring_basis]:
                        shorter_ring_basis.add(tuple(current_ring))

                # If the adjacent atom is not a ring atom, skip it
                elif (adjacent_atom not in self.ring_atoms):

                    continue
                
                # If the adjacent atom is already part of the current ring, skip it
                elif adjacent_atom in current_ring:

                    continue
                
                # If the ring size exceeds 12 atoms, skip it. And if the ring size is larger than the smallest ring size of the startung atom, skip it. (we want the smallest ring)
                elif (len(current_ring) > self.smallest_ring_size_per_atom[atom]):
                    continue

                else:
                    # Expand the current ring with the adjacent atom and add it to the queue
                    expanded_ring = current_ring + [adjacent_atom]

                    if tuple(sorted(expanded_ring)) not in [tuple(sorted(ring)) for ring in shorter_ring_basis]:

                        atoms_queue.add(tuple(expanded_ring))

        # Convert the set back to a list before returning
        
        for ring in shorter_ring_basis:
            
            # If ring is larger than 8, is should be too flexible. Measure for now: number of ring atoms that are part of double bonds. 
            # If less than 60% of the ring atoms are part of double bonds, skip it.
            if (len(ring) > 8) & (sum([True for atom in ring if atom in self.double_bond_atoms])/len(ring) < 0.6):

                continue

            elif tuple(sorted(ring)) not in [tuple(sorted(ring)) for ring in self.shorter_ring_basis]:
                self.shorter_ring_basis.append(list(ring))

            else:

                continue


    def get_ring_atoms(self) -> set:
        """
        Returns a set of atoms that are part of at least one cycle in the graph.
        """
        # Create a set of atoms that are part of at least one cycle in the graph using a list comprehension
        ring_atoms = set(atom for cycle in self.cycle_basis for atom in cycle)
        return ring_atoms

    

    def get_minimum_ring_size_per_atom(self) -> dict:
        """
        Determines the smallest ring each ring atom is part of.

        Args:
            all_ring_atoms (list): list of all atoms that are part of ring.

        Returns:
            dict: dictionary containing the smallest ring size (value of dict) one atom (key of dict) is part of.
        """

        # Create a dictionary with the smallest ring size for each ring atom
        minimum_ring_size_per_atom = defaultdict(lambda: float('inf'))

        # Loop over all rings in the cycle basis
        for ring in self.cycle_basis:
            # Loop over all atoms in the ring
            for atom in ring:
                # Update the smallest ring size for each atom in the ring, if the current ring is smaller than the stored smallest ring size
                minimum_ring_size_per_atom[atom] = min(len(ring), minimum_ring_size_per_atom[atom])
        # Return the dictionary
        return dict(minimum_ring_size_per_atom)


    def set_up_queue(self, atom) -> list:
        """
        Get all adjacent atoms of atom that are part of a ring
        creating a set of tuples, as set_up_queue(atom) method returns a list of lists containing the adjacent atoms of atom that are part of a ring.
        The map() function is then used to apply the tuple() function to each row of the list of list, creating a list of tuples.
        Finally, the set() function is used to remove any duplicate tuples in the list and return a set of unique tuples.
        Shape of [tuple([atom, adjacent_atom1]), tuple([atom, adjacent_atom2]), ....]

        Returns:
            list: queue for a ring vertex to initiate ring detection.
        """
    
        return set(tuple([atom, adjacent_atom]) for adjacent_atom in self.graph[atom] if adjacent_atom in self.ring_atoms)

    def get_ring_basis_with_smallest_rings(self) -> list:
        """
        Removes redundant ring systems. Definition of a ring: The shortest path from an initial ring atom back to itself with a minimum ring size of 3. 

        Args:
            basis (list): _description_
            minimum_ring_sizes_per_atom (dict): _description_

        Returns:
            list: list of list, ring basis with smallest ring sizes. 
        """

        final_ring_basis = []

        # Loop over all rings in the ring basis
        for ring in self.shorter_ring_basis:
            
            # Check if the ring should be removed, i.e. if all atoms in the ring are part of a other smaller ring
            should_be_removed = all([len(ring) > self.smallest_ring_size_per_atom[vertex] for vertex in ring ])

            # If the ring should not be removed, add it to the final ring basis
            if not should_be_removed:

                final_ring_basis.append(ring)
        # Return the final ring basis
        return final_ring_basis

    def check_atom_in_ring(self, atom):
        """
        Check if the given atom is part of any ring in the molecule.

        Args:
            atom (int): Index of the atom to check.

        Returns:
            bool: True if the atom is part of a ring, False otherwise.
        """

        if len(self.rings):

            return False
        
        return any(atom in ring for ring in self.rings)

    def number_of_atoms_in_ring(self, atom_list: list, ring: list):
        """
        Counts the number of atoms in a given ring from a list of atoms.

        Args:
            atom_list (list): list of atoms
            ring (list): ring

        Returns:
            int: number of atoms in the ring
        """
        return sum(atom in ring for atom in atom_list)



    def get_atoms_rings(self, atom: int):
        """
        Get the indices of the rings in which an atom is present.

        Args:
            atom (int): The index of the atom.

        Returns:
            list: A list of indices of the rings in which the atom is present.
        """

        rings = []

        # Loop over all rings in the ring basis
        for i, ring in enumerate(self.rings):
            # Check if the atom is part of the ring
            if atom in ring:
                # If the atom is part of the ring, add the index of the ring to the list of rings
                rings.append(i)
        
        return rings


    def get_common_ring(self, atoms, rings):
        """
        Returns the smallest ring that contains all of the given atoms.

        Args:
            atoms (list): A list of atoms.
            rings (list): A list of rings.

        Returns:
            list: The smallest ring that contains all of the given atoms.
        """
        common_rings = [ring for ring in rings if all(atom in ring for atom in atoms)]
        return min(common_rings, key=len)


    def get_smallest_ring_of_atoms(self, atoms):
        """
        Get the smallest ring that contains all given atoms.

        Args:
            atoms (list): List of atom indices to look for in the rings.

        Returns:
            list: List of all smallest rings containing the given atoms.
        """
        # Get all rings that contain all of the given atoms
        rings_of_atoms = [ring for ring in self.rings if set(atoms).issubset(ring)]
        # Get the smallest ring
        min_len = min(len(ring) for ring in rings_of_atoms)
        # Return all rings that have the same length as the smallest ring
        return [ring for ring in rings_of_atoms if len(ring) == min_len]



