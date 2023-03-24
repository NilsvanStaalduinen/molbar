module derivatives

use bond_derivatives, only: get_bond_derivatives
use angle_derivatives, only: get_angle_derivatives
use dihedral_derivatives, only: get_dihedral_derivatives
use repulsion_derivatives, only: get_repulsion_derivatives
implicit none
public :: get_derivatives
integer, parameter :: wp = selected_real_kind(15)
contains

subroutine get_derivatives(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
    dihedrals, ideal_dihedrals, repulsive_partner, charges, k_bonds, k_angles, k_dihedrals, gradient, hessian)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
        integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsive_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
        real(8), intent(out) :: gradient(n_atoms*3), hessian(n_atoms*3, n_atoms*3)

        gradient = 0.0_wp
        hessian = 0.0_wp

        call get_bond_derivatives(geometry, bonds, ideal_bonds, k_bonds, gradient, hessian)

        call get_angle_derivatives(geometry, angles, ideal_angles, k_angles, gradient, hessian)

        call get_dihedral_derivatives(geometry, dihedrals, ideal_dihedrals, k_dihedrals, gradient, hessian)

        call get_repulsion_derivatives(geometry, repulsive_partner, charges, gradient, hessian)

end subroutine

end module derivatives


