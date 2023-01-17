import molbar.idealization.fortran_numerical_derivatives as fder
import numpy as np
import sys

class FNum_Derivatives:
  

    def __init__(self, n_atoms, n_core_atoms, geometry, bonds, angles, dihedrals, k_bond, k_angle, k_dihedral, q2) -> None:

        self.n_atoms = n_atoms

        self.n_core_atoms = n_core_atoms

        self.fgeometry = np.asfortranarray(geometry)

        self.bonding_partner = np.asfortranarray([[bond[0]+1, bond[1]+1] for bond in bonds])

        self.ideal_bonds = np.asfortranarray([bond[2] for bond in bonds])

        self.angle_partner = np.asfortranarray([[angle[0]+1, angle[1]+1, angle[2]+1] for angle in angles])

        self.ideal_angles = np.asfortranarray([angle[3] for angle in angles])

        self.dihedral_partner = np.asfortranarray([[dihedral[0]+1, dihedral[1]+1, dihedral[2]+1, dihedral[3]+1] for dihedral in dihedrals])

        self.ideal_dihedrals = np.asfortranarray([dihedral[4] for dihedral in dihedrals])

        self.k_bond = k_bond

        self.k_angle = k_angle

        self.k_dihedral = k_dihedral

        self.q2 = q2

    def get_hessian(self):

        hessian_array = fder.derivatives.get_hessian(self.n_atoms, self.n_core_atoms,self.fgeometry, self.bonding_partner, self.ideal_bonds, self.angle_partner, self.ideal_angles, self.dihedral_partner, self.ideal_dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        ndim = self.n_atoms*3

        triu_indices = np.triu_indices(ndim)

        tril_indices = np.tril_indices(ndim, -1)

        hessian = np.zeros((ndim,ndim))
        
        hessian[triu_indices] = hessian_array

        hessian[tril_indices] = hessian.T[tril_indices]

        self.hessian = hessian

        return self.hessian

    def get_reg_inv_hessian(self) :

        self.get_hessian()

        if self.is_pos_def(self.hessian):

            return np.linalg.inv(self.hessian)

        else:
           
            identity = np.eye(self.hessian.shape[0])

            eps = 1e-8

            matrix = self.hessian + eps * identity 

            eps_max = np.diagonal(self.hessian).mean()

            while not self.is_pos_def(matrix) and eps <= eps_max:

                eps *= 10.0

                matrix = self.hessian + eps * identity 
            
            if eps > eps_max:

                raise ValueError

            self.hessian = matrix.copy()
            
            return np.linalg.inv(self.hessian)

    def is_pos_def(self, matrix):

        return np.all(np.linalg.eigvals(matrix) >  0)


    def get_gradient(self): 

        self.gradient = fder.derivatives.get_gradient(self.n_atoms, self.n_core_atoms,self.fgeometry, self.bonding_partner, self.ideal_bonds, self.angle_partner, self.ideal_angles, self.dihedral_partner, self.ideal_dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        return self.gradient

    def get_energy(self): 

        self.energy = fder.derivatives.get_energy(self.n_atoms, self.n_core_atoms,self.fgeometry, self.bonding_partner, self.ideal_bonds, self.angle_partner, self.ideal_angles, self.dihedral_partner, self.ideal_dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        return self.energy


       
