
import numpy as np
import os
from molbar2.force_field.energy import energy
from molbar2.force_field.derivatives import FF_Derivatives
import json 
import sys


class ForceFieldOpt:

    def __init__(self, starting_geometry, n_atoms, atoms, bonds, core_atoms, fixed_atoms, adjacent_atoms, core_atoms_for_adjacent_atoms, k=1e3, charge_product=1.0, file_path = "coord.xyz", fragment_id = 1, verbose=False) -> None:

        with open(os.path.join(os.path.dirname(__file__), "..", "helper", 'covalent_radii.json')) as json_file:

            self.covalent_radii = json.load(json_file)

        self.starting_geometry = starting_geometry

        self.n_atoms = n_atoms

        self.atoms = atoms

        self.bonds = bonds

        self.core_atoms = core_atoms

        self.fixed_atoms = fixed_atoms

        if len(fixed_atoms) > 0:

            self.fixed_core_atoms = np.unique(np.concatenate([core_atoms, fixed_atoms], dtype=int))

        else:
            self.fixed_core_atoms = core_atoms

        self.adjacent_atoms = adjacent_atoms

        self.all_atoms = np.array(range(n_atoms))

        self.core_atoms_for_adjacent_atoms = core_atoms_for_adjacent_atoms

        self.k = k

        self.charge_product = charge_product

        self.opt_path = file_path.replace(".xyz", "") + "_" + str(fragment_id) + ".opt" 

        if os.path.isfile(self.opt_path):

            os.remove(self.opt_path)

        self.verbose = verbose

        en = energy(starting_geometry, self.atoms, self.bonds, self.fixed_core_atoms, self.adjacent_atoms, self.covalent_radii, self.k, opttype="core")

        self.energies = [en]

        if self.verbose:

            self.print_geometry(starting_geometry)

    def opt(self):

        self.opt_core()

        self.opt_adjacent()

        try:

            return self.final_geometry

        except ValueError:

            return self.starting_geometry

    def opt_core(self):

        updated_geometry = self.opt_step_core(self.starting_geometry)

        en = energy(updated_geometry, self.atoms, self.bonds, self.fixed_core_atoms, self.adjacent_atoms, self.covalent_radii, self.k, opttype="core")

        self.energies.append(en)

        if self.verbose:

            self.print_geometry(updated_geometry)

        for _ in range(1000):

            updated_geometry = self.opt_step_core(updated_geometry)

            en = energy(updated_geometry, self.atoms, self.bonds, self.fixed_core_atoms, self.adjacent_atoms, self.covalent_radii, self.k, opttype="core")

            self.energies.append(en)

            if np.abs(self.energies[-1] - self.energies[-2]) < 1e-5:

                break

            if self.verbose:
            
                self.print_geometry(updated_geometry)

        self.core_opt_geometry = updated_geometry


    def opt_step_core(self, last_geometry):

        Derivatives = FF_Derivatives(last_geometry, self.atoms, self.bonds, self.core_atoms, self.fixed_core_atoms, self.covalent_radii, self.k, self.charge_product)

        gradient = Derivatives.get_analytical_gradient()

        hessian = Derivatives.get_analytical_hessian()

        dx = np.zeros((self.n_atoms, 3))

        lamda = 0.01*np.diagonal(hessian).mean()

        dI = np.diag(3*len(self.core_atoms)*[lamda])

        try:
        
            dx_core = np.linalg.solve(hessian+dI, gradient).reshape(-1, 3)

        except np.linalg.LinAlgError:

            return last_geometry

        for i, core_atom in enumerate(self.core_atoms):

            dx[core_atom, :] = dx_core[i, :]

        for adjacent_atom in self.adjacent_atoms:

            core_atom_for_adjacent_atom = self.core_atoms_for_adjacent_atoms[adjacent_atom]
            
            try:

                j = np.argwhere(self.core_atoms == core_atom_for_adjacent_atom).flatten()[0]

                dx[adjacent_atom, :] = dx_core[j, :]
            
            except IndexError:

                pass

        return last_geometry - dx

    def opt_adjacent(self):

        updated_geometry = self.opt_step_core(self.core_opt_geometry)

        en = energy(updated_geometry, self.atoms, self.bonds, self.fixed_core_atoms, self.adjacent_atoms, self.covalent_radii,self.k, opttype="adjacent")

        self.energies.append(en)

        if self.verbose:
            
            self.print_geometry(updated_geometry)

        for _ in range(1000):

            updated_geometry = self.opt_step_adjacent(updated_geometry)

            en = energy(updated_geometry, self.atoms, self.bonds, self.fixed_core_atoms, self.adjacent_atoms, self.covalent_radii, self.k, opttype="adjacent")

            self.energies.append(en)

            if np.abs(self.energies[-1] - self.energies[-2]) < 1e-5:

                break

            if self.verbose:
            
                self.print_geometry(updated_geometry)
        
        self.final_geometry = updated_geometry

    def opt_step_adjacent(self, last_geometry):

        Derivatives = FF_Derivatives(last_geometry, self.atoms, self.bonds, self.adjacent_atoms, self.all_atoms, self.covalent_radii, self.k, self.charge_product)

        gradient = Derivatives.get_analytical_gradient()

        hessian = Derivatives.get_analytical_hessian()
        
        lamda = 0.01*np.diagonal(hessian).mean()

        dI = np.diag(3*len(self.adjacent_atoms)*[lamda])

        try:

            dx_adjacent = np.linalg.solve(hessian+dI, gradient).reshape(-1, 3)

        except np.linalg.LinAlgError:

            return last_geometry

        dx = np.zeros((self.n_atoms, 3))

        for adjacent_atom in self.adjacent_atoms:

            i = np.argwhere(self.adjacent_atoms == adjacent_atom).flatten()[0]

            dx[adjacent_atom, :] = dx_adjacent[i, :]

        return last_geometry - dx

    def print_geometry(self, geometry):

        with open(self.opt_path, "a") as output:

            print(self.n_atoms, file=output)
            print(float(self.energies[-1]), file=output)
            
            for j in range(self.n_atoms):

                print('{:<4s}\t{:>11.5f}\t{:>11.5f}\t{:>11.5f}'.format(self.atoms[j], geometry[j][0], geometry[j][1], geometry[j][2]), file=output)

