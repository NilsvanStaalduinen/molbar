module derivatives

    implicit none

contains

    subroutine get_derivatives(n_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q, gradient, hessian)

        implicit none

        intrinsic :: selected_real_kind, size
        
        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:)
        real(wp), intent(in) :: k_bonds, k_angles, k_dihedrals, q
        real(8), intent(out) :: gradient(n_atoms*3), hessian(((n_atoms*3+1)*n_atoms*3)/2)
        real(wp) :: r_cov(118), eps

        r_cov =  (/  &
            & 0.32,0.46, & ! H,He
            & 1.20,0.94,0.77,0.75,0.71,0.63,0.64,0.67, & ! Li-Ne
            & 1.40,1.25,1.13,1.04,1.10,1.02,0.99,0.96, & ! Na-Ar
            & 1.76,1.54, & ! K,Ca
            &           1.33,1.22,1.21,1.10,1.07,1.04,1.00,0.99,1.01,1.09, & ! Sc-Zn
            &           1.12,1.09,1.15,1.10,1.14,1.17, & ! Ga-Kr
            & 1.89,1.67, & ! Rb,Sr
            &           1.47,1.39,1.32,1.24,1.15,1.13,1.13,1.08,1.15,1.23, & ! Y-Cd
            &           1.28,1.26,1.26,1.23,1.32,1.31, & ! In-Xe
            & 2.09,1.76, & ! Cs,Ba
            &      1.62,1.47,1.58,1.57,1.56,1.55,1.51, & ! La-Eu
            &      1.52,1.51,1.50,1.49,1.49,1.48,1.53, & ! Gd-Yb
            &           1.46,1.37,1.31,1.23,1.18,1.16,1.11,1.12,1.13,1.32, & ! Lu-Hg
            &           1.30,1.30,1.36,1.31,1.38,1.42, & ! Tl-Rn
            & 2.01,1.81, & ! Fr,Ra
            &      1.67,1.58,1.52,1.53,1.54,1.55,1.49, & ! Ac-Am
            &      1.49,1.51,1.51,1.48,1.50,1.56,1.58, & ! Cm-No
            &           1.45,1.41,1.34,1.29,1.27,1.21,1.16,1.15,1.09,1.22, & ! Lr-Cn
            &           1.22,1.29,1.46,1.58,1.48,1.41 /) ! Nh-Og

        eps = 0.0001_wp

    end subroutine get_derivatives

end module derivatives



