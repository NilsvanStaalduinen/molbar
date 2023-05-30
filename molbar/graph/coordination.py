import numpy as np
from molbar.data.parameter import Parameter
from scipy.spatial.distance import cdist

class Coordination:

    def __init__(self, n_atoms = None, geometry = None, atoms = None) -> None:

        if not hasattr(self, "n_atoms"):

            self.n_atoms = n_atoms

        if not hasattr(self, "geometry"):

            self.geometry = geometry
        
        if not hasattr(self, "atoms"):

            self.atoms = atoms
        

    def classify_coordination(self):
        """
        Classifies the coordination of each atom in the molecule.
        """

        self.get_rij0()

        self.cn_d3 = np.sum(self.get_floating_coordination_matrix(), axis=1)

        self.modify_rij0()

        self.cn_matrix = np.where(self.rij < self.rij0, 1, 0)

        if hasattr(self, "bonds"):
            
            for bond in self.bonds:
        
                    self.cn_matrix[bond[0], bond[1]] = 1

                    self.cn_matrix[bond[1], bond[0]] = 1

        self.coordination_number = np.sum(self.cn_matrix, axis=1)

        # Calculates the ideal bond lengths
        self._get_bond_constraints()
        
        del self.cn_d3

        del self.covalent_radii

    def get_rij0(self):

        covalent_radii_table = Parameter().get_covalent_radii()

        self.covalent_radii = np.array([covalent_radii_table[atom] for atom in self.atoms])

        rij0 = np.zeros((self.n_atoms, self.n_atoms))

        for i in range(self.n_atoms):
             
             for j in range(self.n_atoms):
                  
                  if j > i:

                    r0 = self.covalent_radii[i] + self.covalent_radii[j]
                  
                    rij0[i,j] += r0

                    rij0[j,i] += r0
        

        self.rij0 = rij0

        
    def modify_rij0(self):

        #nuclei_charges_table = self.get_nuclei_charge_parameter()
        Param = Parameter()

        en_table = Param.get_pauling_en()

        cnfak_table = Param.get_cnfak()

        per_fak_table = Param.get_perfak()

        #nuclei_charges = [nuclei_charges_table[atom] for atom in self.atoms] 
 
        periods = [Param.get_period_per_element(Z) for Z in self.nuclei_charges]

        en = np.array([en_table[Z-1] for Z in self.nuclei_charges])

        cnfak = np.array([cnfak_table[Z-1] for Z in self.nuclei_charges])

        per_fak = np.array([per_fak_table[p-1] for p in periods])

        for i in range(self.n_atoms):
             
             for j in range(self.n_atoms):
                  
                  if j > i:

                    r_sft = (cnfak[i]*self.cn_d3[i] + cnfak[j]*self.cn_d3[j])*0.529177

                    delta_en = np.abs(en[i] - en[j])

                    k1 = 5e-3*(per_fak[i,0] + per_fak[j,0])

                    k2 = 5e-3*(per_fak[i,1] + per_fak[j,1])

                    factor = (1-k1*delta_en - k2*delta_en**2)

                    self.rij0[i,j] += r_sft

                    self.rij0[j,i] += r_sft
                    
                    self.rij0[i,j] *= factor

                    self.rij0[j,i] *= factor

    def get_floating_coordination_matrix(self) -> float:

        self.rij = cdist(self.geometry, self.geometry)

        np.fill_diagonal(self.rij, 1.0)

        rij_ratio = self.rij0/self.rij

        k1 = 16

        k2 = 4./3.

        matrix = 1/(1+np.exp(-k1*(k2*rij_ratio-1)))

        np.fill_diagonal(matrix, 0)

        return matrix

    def _get_bond_constraints(self):
            """
            Gets the ideal bond lengths for each bond in the molecule.
            """

            if hasattr(self, "bonds"):

                # Get the bonds from the connectivity matrix
                
                # and adds the bonds to the list of bonds (which might be already given by .inp file)
                bonds = [sorted(bond) for bond in np.argwhere(self.cn_matrix == 1).tolist() if (bond[1] > bond[0]) &  (any([True if (given_bond == bond) else False for given_bond in self.bonds]) != True)]

                self.bonds = self.bonds + bonds

            else:

                # Get the bonds from the connectivity matrix

                bonds = [sorted(bond) for bond in np.argwhere(self.cn_matrix == 1).tolist() if (bond[1] > bond[0])]

                self.bonds = bonds

            # Calculates the ideal bond lengths
            ideal_bonds = [self._get_bond_length(bond) for bond in bonds]

            # Adds the ideal bond lengths to the list of ideal bond lengths

            if hasattr(self, "ideal_bonds"):

                self.ideal_bonds = self.ideal_bonds + ideal_bonds
            
            else:
                    
                self.ideal_bonds = ideal_bonds
        
    def _get_bond_length(self, bond: list) -> float:
        """
        Calculates the ideal bond length between two atoms.

        Args:
            bond (list): list of two atomic indices

        Returns:
            float:    ideal bond length
        """

        return self.covalent_radii[bond[0]]+self.covalent_radii[bond[1]]

