import numpy as np
import sys

class NumDerivatives:

    def __init__(self,h=1e-3) -> None:
        
        self.h = h

        self.dimensions = 3*self.n_atoms

        self.gradient = self.get_gradient()

        self.hessian = self.get_hessian()

        self.energy = self.get_energy(True)


    def get_gradient(self):

        gradient = []
        
        for a in range(self.n_atoms):

            for x in range(3):

                self.current_geometry[a, x] += self.h

                e_plus_h = self.get_energy()

                self.current_geometry[a, x] += -2*self.h

                e_minus_h = self.get_energy()

                self.current_geometry[a, x] += self.h

                gradient.append((e_plus_h-e_minus_h)/(2*self.h))

        return np.array(gradient)


    def get_hessian(self):

        hessian_1d = []
        
        for a in range(self.n_atoms):

            for x in range(3):

                for b in range(self.n_atoms):

                    for y in range(3):

                        if (b > a) | ((b == a) & (y > x)):

                            hessian_1d.append(self.get_hessian_abxy(a,b,x,y))

                        elif (b == a) & (y == x):

                            hessian_1d.append(self.get_hessian_aaxx(a,x))

                        else:

                            continue

        indices = np.triu_indices(self.dimensions)

        hessian_2d = np.zeros((self.dimensions,self.dimensions))

        hessian_2d[indices] = hessian_1d

        hessian_2d = hessian_2d + hessian_2d.T - np.diag(np.diag(hessian_2d))

        return hessian_2d

    def get_hessian_abxy(self,a,b,x,y):

        self.current_geometry[a,x] += self.h

        self.current_geometry[b,y] += self.h

        e_plus_plus_h = self.get_energy()

        self.current_geometry[b,y] += -2*self.h

        e_plus_minus_h = self.get_energy()

        self.current_geometry[a,x] += -2*self.h

        self.current_geometry[b,y] += +2*self.h

        e_minus_plus_h = self.get_energy()

        self.current_geometry[b,y] += -2*self.h

        e_minus_minus_h = self.get_energy()

        self.current_geometry[a,x] += self.h

        self.current_geometry[b,y] += self.h

        energy = (e_plus_plus_h-e_plus_minus_h-e_minus_plus_h+e_minus_minus_h)/(4*self.h**2)

        return energy

        
    def get_hessian_aaxx(self, a,x):

        e = self.get_energy()

        self.current_geometry[a,x] += self.h

        e_plus_h = self.get_energy()

        self.current_geometry[a,x] += -2*self.h

        e_minus_h = self.get_energy()

        self.current_geometry[a,x] += self.h

        energy = (e_plus_h+e_minus_h-2*e)/(self.h**2)

        return energy


    def get_energy(self, debug=False):

        self.E_bond = self.bond_attraction()

        self.E_angle = self.angle_attraction()

        self.E_dihedral = self.dihedral_attraction()

        self.E_rep = self.repulsion()

        #E_sum =  self.E_bond + self.E_angle + self.E_dihedral + self.E_rep

        E_sum =  self.E_bond + self.E_angle + self.E_rep

        if debug == True:

            print(round(E_sum,5), round(self.E_bond,5), round(self.E_angle,5), round(self.E_dihedral,5), round(self.E_rep,5))

        return E_sum

        #return E_bond+E_dihedral+E_angle

    def bond_attraction(self):

        E_att = 0

        for bond in self.bonds:

            d_ideal = bond[2]

            d = self.calulcate_distance(bond[0], bond[1])

            E_att += self.k_bond*(d_ideal-d)**2
            
        return E_att

    def angle_attraction(self):

        E_att = 0

        for angle in self.angles:

            theta_ideal = angle[3]

            theta = self.calculate_angle(angle[0], angle[1], angle[2])

            E_att += self.k_angle*(theta_ideal-theta)**2
            
        return E_att

    def dihedral_attraction(self):

        E_att = 0

        for dihedral in self.dihedrals:

            theta_ideal = dihedral[4]

            theta = self.calculate_dihedral(dihedral[0], dihedral[1], dihedral[2], dihedral[3])

            E_att += self.k_dihedral*(theta_ideal-theta)**2
            
        return E_att

    def repulsion(self):

        E_nuc = 0

        for i in range(self.n_core_atoms):

            for j in range(self.n_atoms):

                if (j > i):

                    E_rep_ij = self.q2/(np.linalg.norm(self.current_geometry[i] - self.current_geometry[j])+0.001)

                    E_nuc += E_rep_ij

        return E_nuc

    def calulcate_distance(self, i, j):

        return np.linalg.norm(self.current_geometry[i] - self.current_geometry[j])

    def calculate_angle(self, i, j, k):

        r_ij = self.current_geometry[i] - self.current_geometry[j]

        r_kj = self.current_geometry[k] - self.current_geometry[j]

        cos_theta = np.dot(r_ij, r_kj)

        sin_theta = np.linalg.norm(np.cross(r_ij, r_kj))

        theta = np.arctan2(sin_theta, cos_theta)

        return 180.0 * theta / np.pi

    def calculate_dihedral(self, i, j, k, l):
        """Praxeolitic formula
        1 sqrt, 1 cross product"""
        p0 = self.current_geometry[i]
        p1 = self.current_geometry[j]
        p2 = self.current_geometry[k]
        p3 = self.current_geometry[l]

        b0 = -1.0*(p1 - p0)
        b1 = p2 - p1
        b2 = p3 - p2

        # normalize b1 so that it does not influence magnitude of vector
        # rejections that come next
        b1 /= np.linalg.norm(b1)

        # vector rejections
        # v = projection of b0 onto plane perpendicular to b1
        #   = b0 minus component that aligns with b1
        # w = projection of b2 onto plane perpendicular to b1
        #   = b2 minus component that aligns with b1
        v = b0 - np.dot(b0, b1)*b1
        w = b2 - np.dot(b2, b1)*b1

        # angle between v and w in a plane is the torsion angle
        # v and w may not be normalized but that's fine since tan is y/x
        x = np.dot(v, w)
        y = np.dot(np.cross(b1, v), w)
        return np.degrees(np.arctan2(y, x))









        
        