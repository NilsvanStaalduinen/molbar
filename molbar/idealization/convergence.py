import numpy as np
from molbar.exceptions.error import InitialMinimum, OptConvergence

class Convergence:

    def __init__(self) -> None:

        pass

    def test_convergence_in_step(self):

        self.test_energy_convergence()

        self.test_spurious_convergence()

        self.test_dx_convergence()

    def test_spurious_convergence(self):

        test = 0.0

        den = max(self.energy, 0.5*self.ndim)

        for i in range(self.ndim):

            temp = np.abs(self.gradient[i])*max(np.abs(self.x[i]), 1.0)/den

            if temp > test:

                test = temp

        if test<self.tolmin:

            self.idealized_geometry = self.x.reshape(-1,3)

            raise OptConvergence("spurious")

    def test_dx_convergence(self):

        test = 0.0

        #for i in range(self.ndim):

        #    temp = np.abs(self.x[i]-self.x_old[i])/max(np.abs(self.x[i]), 1.0)

        #    if temp > test:

        #        test = temp

        if np.max(np.abs((self.x-self.x_old))) < self.tolx:

            self.idealized_geometry = self.x.reshape(-1,3)

            raise OptConvergence("dx")

    def test_energy_convergence(self):

        if self.energy < self.tole:

            self.idealized_geometry = self.x.reshape(-1,3)

            raise OptConvergence("energy_zero")

        if np.abs(self.energy - self.old_energy) < self.tole:

            self.idealized_geometry = self.x.reshape(-1,3)

            raise OptConvergence("energy_difference")


    def test_initial_guess(self):

        test = 0.0

        for i in range(self.ndim):

            if np.abs(self.gradient[i]) > test:

                test = np.abs(self.gradient[i])

        if test < 0.01*self.tole:

            self.idealized_geometry = self.x.reshape(-1,3)

            raise InitialMinimum