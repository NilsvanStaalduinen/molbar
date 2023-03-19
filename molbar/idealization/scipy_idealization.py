import numpy as np
import os
from scipy.optimize import minimize
import molbar.force_field.analytical_derivatives as fder
import molbar.force_field.energy as fen
from molbar.helper.printer import Printer

class ScipyIdealization:

    def __init__(self) -> None:

        self.prepare_fortran_array()

        self.opt_path = os.path.join(self.debug_path, f"{self.fragment_id+1}.log")

        if os.path.isfile(self.opt_path):

            os.remove(self.opt_path)
        
    def prepare_fortran_array(self):

        self.fbonds = np.asfortranarray([[bond[0]+1, bond[1]+1] for bond in self.bonds]).transpose()

        self.fideal_bonds = np.asfortranarray([bond[2] for bond in self.bonds])

        self.fangles = np.asfortranarray([[angle[0]+1, angle[1]+1, angle[2]+1] for angle in self.angles] ).transpose()

        self.fideal_angles = np.asfortranarray([angle[3] for angle in self.angles])

        self.fdihedrals = np.asfortranarray([[dihedral[0]+1, dihedral[1]+1, dihedral[2]+1, dihedral[3]+1] for dihedral in self.dihedrals]).transpose()

        self.fideal_dihedrals = np.asfortranarray([dihedral[4] for dihedral in self.dihedrals])

        self.get_charges()

    def get_charges(self):

        repulsion = []

        charges = []

        adjacent_atoms = {atom: [] for atom in range(self.n_atoms)}

        for bond in self.bonds:

            adjacent_atoms[bond[0]] += bond[1]

            adjacent_atoms[bond[1]] += bond[0]

        for i in range(self.n_atoms):
            for j in range(self.n_atoms):
                if j > i:
                    ith_adjacent_atoms = set(adjacent_atoms[i])
                    jth_adjacent_atoms = set(adjacent_atoms[j])

                    if len(ith_adjacent_atoms.intersection(jth_adjacent_atoms)) == 0:

                        repulsion.append([i+1,j+1])

                        charges.append(self.q2)

        self.frepulsion = np.asfortranarray(repulsion).transpose()

        self.fcharges = np.asfortranarray(charges).transpose()

        self.args = (self.n_atoms, self.fbonds, self.fideal_bonds, self.fangles, self.fideal_angles, self.fdihedrals, self.fideal_dihedrals, self.frepulsion, self.fcharges, self.k_bond, self.k_angle, self.k_dihedral)

    def run_idealization(self):

        x0 = self.geometry.flatten()

        options = {'maxiter': 1e3, 'xtol': 1e-15, 'disp': False}

        if self.debug:

            res = minimize(get_energy, x0, method='Newton-CG', jac=get_gradient, hess=get_hessian, args=self.args, options=options, callback=self.print_opt_path)

        else:

            res = minimize(get_energy, x0, method='Newton-CG', jac=get_gradient, hess=get_hessian, args=self.args, options=options)
            
        self.idealized_geometry = res.x.reshape(-1, 3)

        self.energy = res.fun

        self.convergence_type = res.success

    def print_opt_path(self, log):

        current_geometry = log.reshape(-1, 3)

        energy = get_energy(log, self.n_atoms, self.fbonds, self.fideal_bonds, self.fangles, self.fideal_angles, self.fdihedrals, self.fideal_dihedrals, self.frepulsion, self.fcharges, self.k_bond, self.k_angle, self.k_dihedral)

        Printer(self.n_atoms, energy, current_geometry, self.atoms, self.opt_path, update="a").print()

def get_energy(x, n_atoms, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral):

    current_geometry = np.asfortranarray(x.reshape(-1,3)).transpose()

    energy = fen.force_field_energy.get_energy(n_atoms, current_geometry, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral)

    return energy

def get_gradient(x, n_atoms, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral):

    current_geometry = np.asfortranarray(x.reshape(-1,3)).transpose()

    gradient, _ = fder.derivatives.get_derivatives(n_atoms, current_geometry, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral)

    return gradient

def get_hessian(x, n_atoms, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral):

    current_geometry = np.asfortranarray(x.reshape(-1,3)).transpose()

    _, hessian = fder.derivatives.get_derivatives(n_atoms, current_geometry, bonds, ideal_bonds, angles, ideal_angles, dihedrals, ideal_dihedrals, repulsion, charges, k_bond, k_angle, k_dihedral)

    return hessian



