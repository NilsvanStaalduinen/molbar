import numpy as np
import molbar.force_field.analytical_derivatives as fder
import molbar.force_field.energy as fen
from numpy.linalg import LinAlgError

class Derivatives:
  
    def __init__(self) -> None:

        self.prepare_fortran_array()

    def prepare_fortran_array(self):

        self.fgeometry = np.asfortranarray(self.x.reshape(-1,3)).transpose()

        self.fbonds = np.asfortranarray([[bond[0]+1, bond[1]+1] for bond in self.bonds]).transpose()

        self.fideal_bonds = np.asfortranarray([bond[2] for bond in self.bonds])

        self.fangles = np.asfortranarray([[angle[0]+1, angle[1]+1, angle[2]+1] for angle in self.angles] ).transpose()

        self.fideal_angles = np.asfortranarray([angle[3] for angle in self.angles])

        self.fdihedrals = np.asfortranarray([[dihedral[0]+1, dihedral[1]+1, dihedral[2]+1, dihedral[3]+1] for dihedral in self.dihedrals]).transpose()

        self.fideal_dihedrals = np.asfortranarray([dihedral[4] for dihedral in self.dihedrals])

        self.frepulsion = np.asfortranarray([[rep[0]+1, rep[1]+1] for rep in self.repulsion]).transpose()

        self.fcharges = np.asfortranarray([rep[2] for rep in self.repulsion]).transpose()

    def get_energy(self):

        current_geometry = np.asfortranarray(self.x.reshape(-1,3)).transpose()

        self.energy = fen.force_field_energy.get_energy(self.n_atoms, current_geometry, self.fbonds, self.fideal_bonds, self.fangles, self.fideal_angles, self.fdihedrals, self.fideal_dihedrals, self.frepulsion, self.fcharges, self.k_bond, self.k_angle, self.k_dihedral)

    def get_derivatives(self):

        current_geometry = np.asfortranarray(self.x.reshape(-1,3)).transpose()

        self.energy = fen.force_field_energy.get_energy(self.n_atoms, current_geometry, self.fbonds, self.fideal_bonds, self.fangles, self.fideal_angles, self.fdihedrals, self.fideal_dihedrals, self.frepulsion, self.fcharges, self.k_bond, self.k_angle, self.k_dihedral)

        self.gradient, self.hessian = fder.derivatives.get_derivatives(self.n_atoms, current_geometry, self.fbonds, self.fideal_bonds, self.fangles, self.fideal_angles, self.fdihedrals, self.fideal_dihedrals, self.frepulsion, self.fcharges, self.k_bond, self.k_angle, self.k_dihedral)

    def get_reg_inv_hessian(self):

        if np.all(np.linalg.eigvals(self.hessian) >  0):

            try:

                self.hessian = np.linalg.inv(self.hessian)
                                             
            except LinAlgError:

                raise LinAlgError

        else:
           
            identity = np.eye(self.hessian.shape[0])

            eps = 1e-8

            self.hessian = self.hessian + eps * identity 

            eps_max = np.diagonal(self.hessian).mean()

            while not np.all(np.linalg.eigvals(self.hessian) >  0) and eps <= eps_max:

                eps *= 10.0

                self.hessian = self.hessian + eps * identity 
            
            if eps > eps_max:

                raise LinAlgError

            try:
            
                self.hessian = np.linalg.inv(self.hessian)

            except LinAlgError:

                raise LinAlgError

        

       
