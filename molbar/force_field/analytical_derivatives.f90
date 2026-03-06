!MolBar - Molecular Barcode Package
!Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
!SPDX-License-Identifier: MIT

!This software is part of the MolBar package for molecular structure analysis
!and barcode generation. It provides functionality for computing molecular
!barcodes from atomic coordinates and structure files.

module derivatives

use bond_derivatives, only: get_bond_derivatives, get_bond_gradient, get_bond_hessian, get_r_derivatives
use angle_derivatives, only: get_angle_derivatives, get_angle_gradient, get_angle_hessian, get_theta_derivatives
use dihedral_derivatives, only: get_dihedral_derivatives, get_dihedral_gradient, get_dihedral_hessian, get_phi_derivatives
use repulsion_derivatives, only: get_repulsion_derivatives, get_repulsion_gradient, get_repulsion_hessian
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


subroutine get_gradient(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
    dihedrals, ideal_dihedrals, repulsive_partner, charges, k_bonds, k_angles, k_dihedrals, gradient)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
        integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsive_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
        real(8), intent(out) :: gradient(n_atoms*3)

        gradient = 0.0_wp

        call get_bond_gradient(geometry, bonds, ideal_bonds, k_bonds, gradient)

        call get_angle_gradient(geometry, angles, ideal_angles, k_angles, gradient)

        call get_dihedral_gradient(geometry, dihedrals, ideal_dihedrals, k_dihedrals, gradient)

        call get_repulsion_gradient(geometry, repulsive_partner, charges, gradient)

end subroutine

subroutine get_hessian(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
    dihedrals, ideal_dihedrals, repulsive_partner, charges, k_bonds, k_angles, k_dihedrals, hessian)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:), charges(:)
        integer, intent(in) ::  n_atoms, bonds(:, :), angles(:, :), dihedrals(:,:), repulsive_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals
        real(8), intent(out) :: hessian(n_atoms*3, n_atoms*3)

        hessian = 0.0_wp

        call get_bond_hessian(geometry, bonds, ideal_bonds, k_bonds, hessian)

        call get_angle_hessian(geometry, angles, ideal_angles, k_angles, hessian)

        call get_dihedral_hessian(geometry, dihedrals, ideal_dihedrals, k_dihedrals, hessian)

        call get_repulsion_hessian(geometry, repulsive_partner, charges, hessian)

end subroutine

subroutine get_wilson(n_atoms, geometry, bonds, ideal_bonds, angles, ideal_angles, &
                      dihedrals, ideal_dihedrals, repulsive_partner, charges, B_matrix)

    implicit none
    integer, intent(in) :: n_atoms
    real(8), intent(in) :: geometry(:, :)
    integer, intent(in) :: bonds(:, :), angles(:, :), dihedrals(:, :), repulsive_partner(:, :)
    real(8), intent(in) :: ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
    real(8), intent(in) :: charges(:)
    real(8), intent(out) :: B_matrix(:, :)

    ! Locals
    integer :: i, j, k, l, m, idx, row, col
    integer :: n_bonds, n_angles, n_dihedrals
    
    ! Distance
    real(8) :: drdx(6), d2rdxdy(21), rij
    ! Angle
    real(8) :: dcosadx(9), d2cosadxdy(45), aijk , bij, cjk, cos_theta, dthetadx(9)
    ! Dihedral
    real(8) :: dcosdx(12), dsindx(12), d2cosdxdy(78), d2sindxdy(78), aijkl, bijk, cjkl, dijkl, dphidx(12), cos_phi, sin_phi

    ! Initialize B_matrix
    B_matrix = 0.0d0
    row = 1
    
    n_bonds = size(ideal_bonds)
    n_angles = size(ideal_angles) 
    n_dihedrals = size(ideal_dihedrals)

    ! -----------------------------
    ! Bond terms → 6 nonzero entries per row
    ! -----------------------------
    do idx = 1, n_bonds
        i = bonds(1, idx)
        j = bonds(2, idx)

        call get_r_derivatives(geometry, i, j, drdx, d2rdxdy, rij)

        ! Fill B_matrix(row, :) for bond derivatives
        ! Atom i contributions (x,y,z)
        B_matrix(row, 3*(i-1)+1) = drdx(1)  ! dr/dx_i
        B_matrix(row, 3*(i-1)+2) = drdx(2)  ! dr/dy_i
        B_matrix(row, 3*(i-1)+3) = drdx(3)  ! dr/dz_i
        
        ! Atom j contributions (x,y,z)
        B_matrix(row, 3*(j-1)+1) = drdx(4)  ! dr/dx_j
        B_matrix(row, 3*(j-1)+2) = drdx(5)  ! dr/dy_j
        B_matrix(row, 3*(j-1)+3) = drdx(6)  ! dr/dz_j

        row = row + 1
    end do

    ! -----------------------------
    ! Angle terms → 9 nonzero entries per row
    ! -----------------------------
    do idx = 1, n_angles
        i = angles(1, idx)
        j = angles(2, idx)
        k = angles(3, idx)

        call get_theta_derivatives(geometry, i, j, k, dcosadx, d2cosadxdy, aijk, bij, cjk)

        cos_theta = aijk / (bij * cjk)
        dthetadx = -dcosadx / sqrt(1.0d0 - cos_theta**2)

        ! Atom i contributions (x,y,z)
        B_matrix(row, 3*(i-1)+1) = dthetadx(1)  ! dtheta/dx_i
        B_matrix(row, 3*(i-1)+2) = dthetadx(2)  ! dtheta/dy_i
        B_matrix(row, 3*(i-1)+3) = dthetadx(3)  ! dtheta/dz_i
        
        ! Atom j contributions (x,y,z)
        B_matrix(row, 3*(j-1)+1) = dthetadx(4)  ! dtheta/dx_j
        B_matrix(row, 3*(j-1)+2) = dthetadx(5)  ! dtheta/dy_j
        B_matrix(row, 3*(j-1)+3) = dthetadx(6)  ! dtheta/dz_j
        
        ! Atom k contributions (x,y,z)
        B_matrix(row, 3*(k-1)+1) = dthetadx(7)  ! dtheta/dx_k
        B_matrix(row, 3*(k-1)+2) = dthetadx(8)  ! dtheta/dy_k
        B_matrix(row, 3*(k-1)+3) = dthetadx(9)  ! dtheta/dz_k

        row = row + 1
    end do

    ! -----------------------------
    ! Dihedral terms → 12 nonzero entries per row
    ! -----------------------------
    do idx = 1, n_dihedrals
        i = dihedrals(1, idx)
        j = dihedrals(2, idx)
        k = dihedrals(3, idx)
        l = dihedrals(4, idx)

        call get_phi_derivatives(geometry, i, j, k, l, dcosdx, d2cosdxdy,dsindx, d2sindxdy, aijkl, bijk, cjkl, dijkl)
        cos_phi = aijkl / (bijk * cjkl)
        sin_phi = dijkl / (bijk * cjkl)
        dphidx = (cos_phi * dsindx - sin_phi * dcosdx) / (cos_phi**2 + sin_phi**2)

        ! Atom i contributions (x,y,z)
        B_matrix(row, 3*(i-1)+1) = dphidx(1)   ! dphi/dx_i
        B_matrix(row, 3*(i-1)+2) = dphidx(2)   ! dphi/dy_i
        B_matrix(row, 3*(i-1)+3) = dphidx(3)   ! dphi/dz_i
        
        ! Atom j contributions (x,y,z)
        B_matrix(row, 3*(j-1)+1) = dphidx(4)   ! dphi/dx_j
        B_matrix(row, 3*(j-1)+2) = dphidx(5)   ! dphi/dy_j
        B_matrix(row, 3*(j-1)+3) = dphidx(6)   ! dphi/dz_j
        
        ! Atom k contributions (x,y,z)
        B_matrix(row, 3*(k-1)+1) = dphidx(7)   ! dphi/dx_k
        B_matrix(row, 3*(k-1)+2) = dphidx(8)   ! dphi/dy_k
        B_matrix(row, 3*(k-1)+3) = dphidx(9)   ! dphi/dz_k
        
        ! Atom l contributions (x,y,z)
        B_matrix(row, 3*(l-1)+1) = dphidx(10)  ! dphi/dx_l
        B_matrix(row, 3*(l-1)+2) = dphidx(11)  ! dphi/dy_l
        B_matrix(row, 3*(l-1)+3) = dphidx(12)  ! dphi/dz_l

        row = row + 1
    end do

end subroutine get_wilson


end module derivatives




