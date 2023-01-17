import numpy as np
import sys
import os
from molbar.exceptions.error import InitialMinimum, OptConvergence, NextStep
from molbar.idealization.fortran_derivatives_wrapper import FNum_Derivatives
from molbar.idealization.convergence import Convergence
from molbar.idealization.lambda_model import LambdaModel
from molbar.helper.printer import Printer

class Idealization(Convergence, LambdaModel):

    def __init__(self) -> None:

        pass
        
    def run_idealization(self):

        self.set_up_func_parameters()

        self.set_up_newton_parameter()

        self.opt_path = os.path.join(self.debug_path, f"{self.fragment_id+1}.log")

        if os.path.isfile(self.opt_path):

            os.remove(self.opt_path)

        try:

            self.newton_method()

        except (InitialMinimum, OptConvergence) as excp:

            self.convergence_type = excp.type

            self.idealized_geometry = self.x.reshape(-1,3)

        self.current_geometry = self.x.reshape(-1,3)


    def set_up_func_parameters(self):

        self.current_geometry = self.geometry.copy()

        self.x = self.geometry.flatten()

        self.k_bond = 1e6

        self.k_angle = 2e3

        self.k_dihedral = 2e3

        self.eps = 1e-6

        self.q2 = 1

    def set_up_newton_parameter(self):

        self.ndim = len(self.x)

        self.maxits = 20000

        self.tolx = 1e-15

        self.tole = 1e-6

        self.toli = 1e-3

        self.tolmin = 1e-12

        self.stpmx = 1000.0

        self.alf = 1e-4

        self.indices = []


    def newton_method(self):
        
        self.get_update()

        if self.debug:

            Printer(self.n_atoms, self.energy, self.geometry, self.atoms, self.opt_path, update="a").print()

        self.test_initial_guess()

        self.calc_maxstep_size()

        self.update_index()

        for _ in range(self.maxits):

            self.x_old = self.x.copy()

            self.old_energy = self.energy

            try:

                self.line_search()

            except NextStep:

                self.current_geometry = self.x.reshape(-1, 3)

                self.update_index()

                if self.debug:

                    Printer(self.n_atoms, self.energy, self.current_geometry, self.atoms, self.opt_path, update="a").print()

                self.get_update()

                self.test_convergence_in_step()

                
    def line_search(self):

        #self.scale_dx()
        
        self.alam = 1.0

        self.calc_alamin()

        for _ in range(100):

            self.x = self.x_old + self.alam*self.dx

            Derivatives = self.get_derivatives()

            self.energy = Derivatives.get_energy()

            if self.alam < self.alamin:

                raise OptConvergence("lambda")

            elif self.energy < self.old_energy + self.alf*self.alam*self.slope:

                raise NextStep

            else:

                tmplam = self.model_lambda()

            self.alam2 = self.alam

            self.energy2 = self.energy

            self.alam = max(tmplam, 0.1*self.alam)

    def get_update(self):

        Derivatives = self.get_derivatives()

        self.gradient = Derivatives.get_gradient()

        self.energy = Derivatives.get_energy()

        try:

            hessian_inv = Derivatives.get_reg_inv_hessian()

            self.dx = -np.dot(hessian_inv, self.gradient)

        except ValueError:

            self.steepest_descent()

        self.slope = np.dot(self.gradient,self.dx)

        if self.slope > 0.0:

            self.steepest_descent()

    def get_derivatives(self):

        Derivatives = FNum_Derivatives(self.n_atoms, self.n_core_atoms, self.x.reshape(-1, 3), self.bonds, self.angles, self.dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        return Derivatives

    def steepest_descent(self):

        self.dx = -self.gradient/(10*np.max(self.gradient))

    def update_index(self):

        self.indices = self.indices[-5:] + [self.get_diastereomeric_index()]

    def calc_maxstep_size(self):
        
        summe = np.sum(self.x**2)

        self.stpmax = self.stpmx*max(np.sqrt(summe), float(self.ndim))


    def scale_dx(self):

        sigma_p2 = np.sum(self.dx**2)

        if sigma_p2 > self.stpmax:

            self.dx *= self.stpmax/sigma_p2



        










