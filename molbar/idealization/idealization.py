import os
import sys
import numpy as np
from molbar.idealization.numerical_derivatives import NumDerivatives
from molbar.idealization.fortran_derivatives_wrapper import FNum_Derivatives
from tqdm import tqdm

class Idealization(NumDerivatives):

    def __init__(self) -> None:

        self.current_geometry = self.geometry.copy()

        self.k_bond = 1e3

        self.k_angle = 1.0

        self.k_dihedral = 1.0

        self.q2 = 1

        self.energy = np.inf

        self.opt_path = self.file.replace(".xyz", f"_{self.fragment_id}.log")

        if os.path.isfile(self.opt_path):

            os.remove(self.opt_path)

        self.opt()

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

            print(_, self.energy)

            if np.abs(self.energy - self.energy_before) < 1e-5:

                break

        self.idealized_geometry = self.current_geometry

        self.print_geometry()

 
    def get_derivatives(self):

        self.energy_before = self.energy

        Derivatives = FNum_Derivatives(self.n_atoms, self.n_core_atoms, self.current_geometry, self.bonds, self.angles, self.dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        #self.gradient = Derivatives.gradient

        #self.hessian = Derivatives.hessian

        NumDerivatives.__init__(self)

        sys.exit()



    def update(self) -> np.ndarray:
        """
        Calculates dx to update geometry during core optimization.

        Args:
            last_geometry (np.ndarray): geometry of molecule of last optimization step.

        Returns:
            np.ndarray: new geometry
        """                

        dx = np.zeros((self.n_atoms, 3))

        lamda = np.diagonal(self.hessian).mean()

        dI = 5*np.diag(3*self.n_atoms*[lamda])

        try:
        
            dx = np.linalg.solve(self.hessian+dI, self.gradient).reshape(-1, 3)

        except np.linalg.LinAlgError:

            return

        self.current_geometry += -dx

    def print_geometry(self):

        if self.debug:

            with open(self.opt_path, "a") as output:

                print(self.n_atoms, file=output)
                print(self.energy, file=output)
                
                for j in range(self.n_atoms):

                    print('{:<4s}\t{:>11.5f}\t{:>11.5f}\t{:>11.5f}'.format(self.atoms[j], self.current_geometry[j][0], self.current_geometry[j][1], self.current_geometry[j][2]), file=output)


    

        

