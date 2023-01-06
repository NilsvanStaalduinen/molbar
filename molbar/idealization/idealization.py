import os
import numpy as np
import sys
from molbar.idealization.fortran_derivatives_wrapper import FNum_Derivatives
from molbar.idealization.numerical_derivatives import NumDerivatives

class Idealization(NumDerivatives):

    def __init__(self) -> None:

        self.current_geometry = self.geometry.copy()

        self.k_bond = 1.0

        self.k_angle = 1.0

        self.k_dihedral = 1.0

        self.q2 = 1.0

        self.refine_force_constants()

        self.max_step = 5.0

        self.tolx = 1e-15

        self.alpha = 1e-4

        self.energy = np.inf

        self.opt_path = self.file.replace(".xyz", f"_{self.fragment_id+1}.log")

        if os.path.isfile(self.opt_path):

            os.remove(self.opt_path)

        self.opt()

        self.idealized_geometry = self.current_geometry

        self.print_geometry()


    def refine_force_constants(self):

        Derivatives = FNum_Derivatives(self.n_atoms, self.n_core_atoms, self.current_geometry, self.bonds, self.angles, self.dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        E_bond = Derivatives.get_bond_attraction()

        E_angle = Derivatives.get_angle_attraction()

        E_dihedral = Derivatives.get_dihedral_attraction()

        if E_bond != 0.0:

            self.k_bond /= E_bond

        if E_angle != 0.0:  

            self.k_angle /= E_angle

        if E_dihedral != 0.0:

            self.k_dihedral /= E_dihedral

        self.q2 = 1.0

    def opt(self) -> None:
        """
        Trigger optimzation for core atoms.
        """

        self.get_derivatives()

        self.print_geometry()  

        self.update()

        for _ in range(100000):

            self.get_derivatives()

            self.print_geometry()

            self.update()

            if np.abs(self.energy - self.energy_before) < 1e-10:

                break

        
    def get_derivatives(self):

        self.energy_before = self.energy

        self.energy, self.gradient, self.hessian = FNum_Derivatives(self.n_atoms, self.n_core_atoms, self.current_geometry, self.bonds, self.angles, self.dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2).get_derivatives()

    def update(self) -> np.ndarray:

        try:
        
            self.p = -np.linalg.solve(self.hessian, self.gradient)

        except np.linalg.LinAlgError:

            return

        self.backtrack_step_length()

    def backtrack_step_length(self):

        self.x_old = self.current_geometry.flatten()

        self.e_old = self.energy

        self.get_slope()

        self.get_lamda_min()

        if self.slope > 0.0:

            return 

        self.lamda = 1.0

        for _ in range(1000):

            self.update_x_with_lamda()

            if self.lamda < self.lamda_min:

                self.x = self.x_old.copy()

                break

            elif self.e <= self.e_old + self.alpha*self.lamda*self.slope:

                break

            else:

                if self.lamda == 1.0:

                    self.lamda_tmp = - self.slope/(2.0*(self.e-self.e_old-self.slope))
                
                else:

                    rhs1 = self.e-self.e_old-self.lamda*self.slope
                    
                    rhs2 = self.e_prev-self.e_old-self.lamda_prev*self.slope

                    a = (rhs1/(self.lamda**2)-rhs2/(self.lamda**2))/(self.lamda-self.lamda_prev)

                    b = ((-self.lamda_prev*rhs1)/(self.lamda**2)+(self.lamda*rhs2)/(self.lamda_prev**2))/(self.lamda-self.lamda_prev)

                    if (a == 0.0):

                        self.lamda_tmp = -self.slope/(-2.0*b)

                    else:

                        disc = b**2-3.0*a*self.slope

                        if disc < 0.0:

                            self.lamda_tmp = 0.5*self.lamda

                        elif b <= 0.0:

                            self.lamda_tmp = (-b+np.sqrt(disc))/(3.0*a)

                        else:
                            
                            self.lamda_tmp = -self.slope/(b+np.sqrt(disc))

                        if self.lamda_tmp > 0.5*self.lamda:

                            self.lamda_tmp = 0.5*self.lamda

            self.lamda_prev = self.lamda

            self.e_prev = self.e

            self.lamda = max(self.lamda_tmp, 0.1*self.lamda)

        self.current_geometry = self.x.reshape(-1,3)


    def update_x_with_lamda(self):

        self.x = self.x_old+self.lamda*self.p

        self.e = FNum_Derivatives(self.n_atoms, self.n_core_atoms, self.x.reshape(-1, 3), self.bonds, self.angles, self.dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2).get_energy()

    def get_slope(self):

        sum_p = np.sqrt(np.sum(self.p**2))/len(self.p)

        if sum_p > self.max_step:

            self.p *= self.max_step/sum_p

        self.slope = np.sum(self.gradient*self.p)


    def get_lamda_min(self):

        test = 0.0

        for i,x in enumerate(self.p):

            temp = np.abs(x)/max(self.x_old[i],1.0)

            if temp > test:

                test = temp

        self.lamda_min = self.tolx / test

    def print_geometry(self):

        if self.debug:

             with open(self.opt_path, "a") as output:

                print(self.n_atoms, file=output)
                print(self.energy, file=output)
                
                for j in range(self.n_atoms):

                    print('{:<4s}\t{:>11.5f}\t{:>11.5f}\t{:>11.5f}'.format(self.atoms[j], self.current_geometry[j][0], self.current_geometry[j][1], self.current_geometry[j][2]), file=output)


        

