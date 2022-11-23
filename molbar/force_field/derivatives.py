
import numpy as np
import os
import json
import sys

class FF_Derivatives:

    def __init__(self, geometry, atoms, bonds, matrix_atoms, interacting_atoms, covalent_radii, k, charge_product) -> None:
        
        self.covalent_radii = covalent_radii
        
        self.geometry = geometry

        self.atoms = atoms

        self.bonds = bonds

        self.matrix_atoms = matrix_atoms

        self.interacting_atoms = interacting_atoms

        self.k = k
  
        self.charge_product = charge_product

        self.eps = 0.0001 


    def get_analytical_gradient(self):

        gradient = []

        for a in self.matrix_atoms: 

            for x in range(3):

                xth_gradient = 0

                for b in self.interacting_atoms:

                    if a > b:

                        bond = [b,a]

                    elif b > a:

                        bond = [a,b]

                    else:

                        continue

                    R_ab = np.linalg.norm(self.geometry[a] - self.geometry[b])

                    x_ab = self.geometry[a,x] - self.geometry[b,x]

                    if bond in self.bonds:

                        atom_a = self.atoms[a]

                        atom_b = self.atoms[b]

                        d_ideal = self.covalent_radii[atom_a] + self.covalent_radii[atom_b]

                        xth_gradient += -2*self.k*x_ab*(d_ideal-R_ab)/(R_ab+self.eps)

                    else:

                        qterm = x_ab/(R_ab+self.eps)**3

                        xth_gradient += -self.charge_product*qterm

                gradient.append(xth_gradient)

        return np.array(gradient)



    def get_analytical_hessian(self):

        triu_elements = []

        ndim = len(self.matrix_atoms)*3

        for a in self.matrix_atoms:

            for x in range(3):

                for b in self.matrix_atoms:

                    if b >= a:

                        for y in range(3):

                            if  (a == b) & (x == y):

                                h_aaxx = self.get_hessian_aaxx(a, x)

                                triu_elements.append(h_aaxx)

                            elif  (a == b) & (y > x):

                                h_aaxy = self.get_hessian_aaxy(a, x, y)

                                triu_elements.append(h_aaxy)

                            elif  (a != b) & (x == y):

                                h_abxx = self.get_hessian_abxx(a, b, x)

                                triu_elements.append(h_abxx)

                            elif  (a != b) & (y != x):

                                h_abxy = self.get_hessian_abxy(a, b, x, y)

                                triu_elements.append(h_abxy)


        triu_indices = np.triu_indices(ndim)

        tril_indices = np.tril_indices(ndim, -1)

        hessian = np.zeros((ndim,ndim))
        
        hessian[triu_indices] = triu_elements

        hessian[tril_indices] = hessian.T[tril_indices]
        
        return hessian


    def get_hessian_aaxx(self, a, x):

        element = 0

        for b in self.interacting_atoms:

            if a > b:

                bond = [b,a]

            elif b > a:

                bond = [a,b]

            else:
                continue

            R_ab = np.linalg.norm(self.geometry[a] - self.geometry[b])

            x_ab = self.geometry[a,x] - self.geometry[b,x]

            if bond in self.bonds:

                atom_a = self.atoms[a]

                atom_b = self.atoms[b]

                d_ideal = self.covalent_radii[atom_a] + self.covalent_radii[atom_b]

                term1 = (2*x_ab**2*(d_ideal-R_ab))/(R_ab+self.eps)**3

                term2 = (2*x_ab**2)/(R_ab+self.eps)**2

                term3 = (2*(d_ideal-R_ab))/(R_ab+self.eps)

                element += self.k*(term1+term2-term3)
            
            else:

                qterm1 = 3*x_ab**2/(R_ab+self.eps)**5

                qterm2 = 1/(R_ab+self.eps)**3

                element += self.charge_product*(qterm1-qterm2)

        return element

    def get_hessian_aaxy(self, a, x, y):

        element = 0

        for b in self.interacting_atoms:

            if a > b:

                bond = [b,a]

            elif b > a:

                bond = [a,b]

            else:
                continue

            R_ab = np.linalg.norm(self.geometry[a] - self.geometry[b])

            x_ab = self.geometry[a,x] - self.geometry[b,x]

            y_ab = self.geometry[a,y] - self.geometry[b,y]

            if bond in self.bonds:

                atom_a = self.atoms[a]

                atom_b = self.atoms[b]

                d_ideal = self.covalent_radii[atom_a] + self.covalent_radii[atom_b]

                term1 = (2*x_ab*y_ab*(d_ideal-R_ab))/(R_ab+self.eps)**3

                term2 = (2*x_ab*y_ab)/(R_ab+self.eps)**2

                element += self.k*(term1 + term2)

            else:

                qterm = (3*x_ab*y_ab)/(R_ab+self.eps)**5

                element += self.charge_product*qterm

        return element


    def get_hessian_abxx(self, a, b, x):

        bond = [a,b]

        R_ab = np.linalg.norm(self.geometry[a] - self.geometry[b])

        x_ab = self.geometry[a,x] - self.geometry[b,x]

        yz = list(set([0,1,2])-set([x]))

        y_ab = self.geometry[a,yz[0]] - self.geometry[b,yz[0]]

        z_ab = self.geometry[a,yz[1]] - self.geometry[b,yz[1]]

        element = 0.0

        if bond in self.bonds:

            atom_a = self.atoms[a]

            atom_b = self.atoms[b]

            d_ideal = self.covalent_radii[atom_a] + self.covalent_radii[atom_b]

            term1 = (2*x_ab**2*(d_ideal-R_ab))/(R_ab+self.eps)**3

            term2 = (2*x_ab**2)/(R_ab+self.eps)**2

            term3 = (2*(d_ideal-R_ab))/(R_ab+self.eps)

            element += self.k*(-term1-term2+term3)

        else:

            qterm1 = (-2*x_ab**2+y_ab**2+z_ab**2)/(R_ab+self.eps)**5

            element += self.charge_product*qterm1

        return element

    def get_hessian_abxy(self, a, b, x, y):

        bond = [a,b]

        R_ab = np.linalg.norm(self.geometry[a] - self.geometry[b])

        x_ab = self.geometry[a,x] - self.geometry[b,x]

        y_ab = self.geometry[a,y] - self.geometry[b,y]

        element = 0.0

        if bond in self.bonds:

            atom_a = self.atoms[a]

            atom_b = self.atoms[b]

            d_ideal = self.covalent_radii[atom_a] + self.covalent_radii[atom_b]

            term1 = (2*x_ab*y_ab*(d_ideal-R_ab))/(R_ab+self.eps)**3

            term2 = (2*x_ab*y_ab/(R_ab+self.eps)**2)
            
            element += self.k*(-term1-term2)
 
        else:

            qterm1 = (3*x_ab*y_ab)/(R_ab+self.eps)**5

            element += self.charge_product*(-qterm1)
            
        return element