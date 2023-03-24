import numpy as np
import os
from scipy.optimize import minimize
import molbar.force_field.analytical_derivatives as fder
import molbar.force_field.energy as fen
from molbar.helper.printer import Printer

class NetwonCG:

    def __init__(self) -> None:

        if self.debug:

            self.opt_path = os.path.join(self.debug_path, f"{self.fragment_id+1}.log")

            if os.path.isfile(self.opt_path):

                os.remove(self.opt_path)
        
        self.args = (self.n_atoms, self.bonds, self.ideal_bonds, self.angles, self.ideal_angles, self.dihedrals, self.ideal_dihedrals, self.repulsion, self.charges, self.k_bond, self.k_angle, self.k_dihedral)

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

        energy = get_energy(log, self.n_atoms, self.bonds, self.ideal_bonds, self.angles, self.ideal_angles, self.dihedrals, self.ideal_dihedrals, self.repulsion, self.charges, self.k_bond, self.k_angle, self.k_dihedral)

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



