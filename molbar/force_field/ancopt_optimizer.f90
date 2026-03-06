!MolBar - Molecular Barcode Package
!Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
!SPDX-License-Identifier: MIT

!This software is part of the MolBar package for molecular structure analysis
!and barcode generation. It provides functionality for computing molecular
!barcodes from atomic coordinates and structure files.

!ANCOpt class for performing geometry optimization using the ANCOpt algorithm.
!The optimizer is adapated from CREST, the work of Philipp Pracht and adapted for use in Molbar.
!Please cite the original CREST paper if you use this code:
!    https://doi.org/10.1063/5.0197592

module ancopt_optimizer
   use force_field_energy, only : get_energy
   use derivatives,        only : get_derivatives, &
                                  get_gradient,    &
                                  get_hessian
   use, intrinsic :: ieee_arithmetic
   implicit none
public :: get_energy_wrapper, get_gradient_wrapper, &
            get_derivatives_wrapper, get_hessian_wrapper
integer, parameter :: wp = selected_real_kind(15)

contains

! Simple wrappers that call the existing functions
subroutine get_energy_wrapper(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                              dihedrals, ideal_dihedrals, repulsion, charges, &
                              k_bonds, k_angles, k_dihedrals, energy)
    implicit none
    real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
    integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsion(:,:)
    real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
    real(8), intent(out) :: energy
    
    call get_energy(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                    dihedrals, ideal_dihedrals, repulsion, charges, &
                    k_bonds, k_angles, k_dihedrals, energy)
end subroutine get_energy_wrapper

subroutine get_gradient_wrapper(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                                dihedrals, ideal_dihedrals, repulsion, charges, &
                                k_bonds, k_angles, k_dihedrals, gradient)
    implicit none
    real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
    integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsion(:,:)
    real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
    real(8),  intent(out) :: gradient(3*n_atoms)
    
    call get_gradient(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                      dihedrals, ideal_dihedrals, repulsion, charges, &
                      k_bonds, k_angles, k_dihedrals, gradient)
end subroutine get_gradient_wrapper

subroutine get_derivatives_wrapper(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                                   dihedrals, ideal_dihedrals, repulsion, charges, &
                                   k_bonds, k_angles, k_dihedrals, gradient, hessian)
    implicit none
    real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
    integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsion(:,:)
    real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
    real(8),  intent(out) :: gradient(3*n_atoms), hessian(3*n_atoms, 3*n_atoms)
    
    call get_derivatives(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                         dihedrals, ideal_dihedrals, repulsion, charges, &
                         k_bonds, k_angles, k_dihedrals, gradient, hessian)
end subroutine get_derivatives_wrapper

subroutine get_hessian_wrapper(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                               dihedrals, ideal_dihedrals, repulsion, charges, &
                               k_bonds, k_angles, k_dihedrals, hessian)
    implicit none
    real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
    integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsion(:,:)
    real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
    real(8),  intent(out) :: hessian(3*n_atoms, 3*n_atoms)
    
    call get_hessian(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                     dihedrals, ideal_dihedrals, repulsion, charges, &
                     k_bonds, k_angles, k_dihedrals, hessian)
end subroutine get_hessian_wrapper

end module ancopt_optimizer
