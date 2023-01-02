import molbar.idealiziation.fortran_numerical_derivatives as fder
import numpy as np

class FNum_Derivatives:
  

    def __init__(self, n_atoms, geometry, bonds, angles, dihedrals, k_bond, k_angle, k_dihedral, q2) -> None:

        self.n_atoms = n_atoms

        self.fgeometry = np.asfortranarray(geometry)

        self.bonding_partner = np.asfortranarray([bond[:2] for bond in bonds])

        self.ideal_bonds = np.asfortranarray([bond[2] for bond in bonds])

        self.angle_partner = np.asfortranarray([angle[:3] for angle in angles])

        self.ideal_angles = np.asfortranarray([angle[3] for angle in angles])

        self.dihedral_partner = np.asfortranarray([dihedral[:4] for dihedral in dihedrals])

        self.ideal_dihedrals = np.asfortranarray([dihedral[4] for dihedral in dihedrals])

        self.k_bond = k_bond

        self.k_angle = k_angle

        self.k_dihedral = k_dihedral

        self.q2 = q2

        self.get_derivatives()

    def get_derivatives(self) -> tuple:

        gradient, hessian_array = fder.derivatives.get_derivatives(self.n_atoms, self.fgeometry, self.bonding_partner, self.ideal_bonds, self.angle_partner, self.ideal_angles, self.dihedral_partner, self.ideal_dihedrals, self.k_bond, self.k_angle, self.k_dihedral, self.q2)

        ndim = self.n_atoms*3

        triu_indices = np.triu_indices(ndim)

        tril_indices = np.tril_indices(ndim, -1)

        hessian = np.zeros((ndim,ndim))
        
        hessian[triu_indices] = hessian_array

        hessian[tril_indices] = hessian.T[tril_indices]

        self.gradient = gradient

        self.hessian = hessian

       
