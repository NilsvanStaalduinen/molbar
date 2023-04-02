import networkx as nx
import numpy as np
from molbar.idealization.idealization import Idealization

class FragmentCat:
    
    def categorize_fragment(self, ith_fragment: int, core_atoms: list):
        """
        Categorizes a fragment based on absolute and relative configuration after idealization

        Parameters
        ----------
        ith_fragment : int
            Index of fragment to be categorized
        core_atoms : list
            List of core atoms in fragment
            
        Returns
        -------
        None
        """

        # Initialize Idealization object for each fragment
        self.init_IdealizationObject(ith_fragment, core_atoms)

        # Create dictionary to convert atom indices to fragment indices (Renumbering atoms to start from 1 and go to number of atoms in fragment)

        self.conversion = {atom: j+1 for j, atom in enumerate(self.all_atom_indices)}

        # Get fragment constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        self.get_frag_constraints()

        # Idealize fragment with force field, and get absolute and relative configuration indices
        self.IdealizationObject.idealize()

        # Store fragment categorization results

        self.final_geometries.append(self.IdealizationObject.idealized_geometry)
        
        self.relconf_indices.append(self.IdealizationObject.relconf_index)

        self.absconf_indices.append(self.IdealizationObject.absconf_index)

        self.convergence_types.append(self.IdealizationObject.convergence_type)

        self.final_energies.append(self.IdealizationObject.energy)

        del self.IdealizationObject

    def init_IdealizationObject(self, ith_fragment: int, core_atoms: list):
        """
        Initializes Idealization object for each fragment
        
        Parameters
        ----------
        ith_fragment : int
            Index of fragment to be categorized
        core_atoms : list
            List of core atoms in fragment
            
        Returns
        -------
        None

        """

        self.IdealizationObject = Idealization(self.debug, get_index = True)

        # Initialize Idealization object for each fragment
        self.IdealizationObject = Idealization(self.debug, get_index = True)

        # Set Idealization object parameters
        self.IdealizationObject.optfilename = str(ith_fragment + 1)
        
        self.IdealizationObject.n_core_atoms = len(core_atoms)

        # Get list of adjacent atoms in fragment by adding core and adjacent atoms
        adjacent_atoms = self.fragment_adjacent_atoms[ith_fragment]

        self.all_atom_indices = core_atoms + adjacent_atoms

        self.IdealizationObject.atoms = self.atoms[self.all_atom_indices]

        self.IdealizationObject.geometry = self.geometry[self.all_atom_indices]

        self.IdealizationObject.priorities = self.priorities_of_atoms_in_fragment[ith_fragment]

        self.IdealizationObject.n_atoms = len(self.all_atom_indices)

        self.IdealizationObject.fragment_id = ith_fragment

        self.IdealizationObject.debug_path = self.debug_path


    def get_frag_constraints(self):
        """
        Gets fragment constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        """
        # Get fragment bond constraints
        self.get_frag_bond_constraints()
        # Get fragment angle constraints
        self.get_frag_angle_constraints()
        # Get fragment dihedral constraints
        self.get_frag_dihedral_constraints()
        # Get fragment repulsion constraints
        self.get_frag_charges()

    def get_frag_bond_constraints(self):

        """
        Gets fragment bond constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        """
         
        constrained_bonds = []

        constraints = []

        # Iterate through bonds and check if all atoms in bond are in fragment
        for i, bond in enumerate(self.bonds):
            
            # If all atoms in bond are in fragment, add bond to constrained_bonds and add constraint to constraints
            if all(atom in self.all_atom_indices for atom in bond):
                # Convert atom indices to fragment indices
                constrained_bonds.append([self.conversion[atom] for atom in bond])
                # Add constraint to constraints
                constraints.append(self.ideal_bonds[i])

        # Convert constrained_bonds and constraints to fortran arrays and add to Idealization object
        self.IdealizationObject.bonds = np.asfortranarray(constrained_bonds).T
        # Convert constraints to fortran array and add to Idealization object
        self.IdealizationObject.ideal_bonds = np.asfortranarray(constraints)

        # Used list comprehension to populate fragment_bonds with the original bonds and their corresponding constraint values. 
        # Also, used the * operator to unpack the bond tuple into its two constituent atoms.
        self.fragment_bonds.append([[*bond, constraints[i]] for i, bond in enumerate(constrained_bonds)])

    def get_frag_angle_constraints(self):
        """
        Gets fragment angle constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        """
             
        constrained_angles = []

        constraints = []

        # Iterate through angles and check if all atoms in angle are in fragment
        for i, angle in enumerate(self.angles):
                # If all atoms in angle are in fragment, add angle to constrained_angles and add constraint to constraints
                if all(atom in self.all_atom_indices for atom in angle):
                    # Convert atom indices to fragment indices
                    constrained_angles.append([self.conversion[atom] for atom in angle])
                    # Add constraint to constraints
                    constraints.append(self.ideal_angles[i]*np.pi/180.0)

        # Convert constrained_angles and constraints to fortran arrays and add to Idealization object
        self.IdealizationObject.angles = np.asfortranarray(constrained_angles).T

        self.IdealizationObject.ideal_angles = constraints

        # Used list comprehension to populate fragment_angles with the original angles and their corresponding constraint values.
        # Also, used the * operator to unpack the angle tuple into its three constituent atoms.
        self.fragment_angles.append([[*angle ,constraints[i]] for i, angle in enumerate(constrained_angles)])

    def get_frag_dihedral_constraints(self):

        """
        Gets fragment dihedral constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        """
         
        constrained_dihedrals = []

        constraints = []
        # Iterate through dihedrals and check if all atoms in dihedral are in fragment
        for i, dihedral in enumerate(self.dihedrals):
                # If all atoms in dihedral are in fragment, add dihedral to constrained_dihedrals and add constraint to constraints
                if all(atom in self.all_atom_indices for atom in dihedral):
                    # Convert atom indices to fragment indices
                    constrained_dihedrals.append([self.conversion[atom] for atom in dihedral])

                    constraints.append(self.ideal_dihedrals[i]*np.pi/180.0)

        self.IdealizationObject.dihedrals =  np.asfortranarray(constrained_dihedrals).T

        self.IdealizationObject.ideal_dihedrals =  np.asfortranarray(constraints)
        # Used list comprehension to populate fragment_dihedrals with the original dihedrals and their corresponding constraint values.
        # Also, used the * operator to unpack the dihedral tuple into its four constituent atoms.
        self.fragment_dihedrals.append([[*dihedral ,constraints[i]] for i, dihedral in enumerate(constrained_dihedrals)])


    def get_frag_charges(self):
        """
        Gets fragment repulsion constraints by converting atom indices to fragment indices, converting to fortran arrays, and appending to Idealization object
        """

        constrained_repulsion = []

        constrained_charges = []

        # Iterate through repulsion and check if all atoms in repulsion are in fragment
        for i, repulsive in enumerate(self.repulsion):
                #  If all atoms in repulsion are in fragment, add repulsion to constrained_repulsion and add constraint to constrained_charges
                if all(atom in self.all_atom_indices for atom in repulsive):
                     
                    constrained_repulsion.append([self.conversion[atom] for atom in repulsive])

                    constrained_charges.append(self.charges[i])
                     
        self.IdealizationObject.repulsion = np.asfortranarray(constrained_repulsion).T

        self.IdealizationObject.charges = np.asfortranarray(constrained_charges)


