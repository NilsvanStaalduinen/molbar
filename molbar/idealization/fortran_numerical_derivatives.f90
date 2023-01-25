module derivatives

    implicit none

contains

    subroutine get_derivatives(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, energy, gradient, hessian)

        implicit none

        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: gradient(n_atoms*3), hessian(((n_atoms*3+1)*n_atoms*3)/2), energy
        integer :: i,j

        call get_energy(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, & 
                        angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                        k_bonds, k_angles, k_dihedrals, q2, energy)

        call get_gradient(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, & 
                        angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                       k_bonds, k_angles, k_dihedrals, q2, gradient)

        call get_hessian(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, &
                           angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, &
                            k_bonds, k_angles, k_dihedrals, q2, hessian)


    end subroutine get_derivatives

    subroutine get_gradient(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, gradient)

        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: gradient(n_atoms*3)
        real(8):: geometry_mod(n_atoms,3)
        integer :: a, x, i
        real(8) :: h, e_plus_h, e_minus_h, dx

        h=0.001_wp

        geometry_mod = geometry

        i = 1

        do a=1, n_atoms

            do x=1, 3

                geometry_mod(a,x) = geometry_mod(a,x) + h

                call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                        angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                        k_bonds, k_angles, k_dihedrals, q2, e_plus_h)

                geometry_mod(a,x) = geometry_mod(a,x) - 2*h

                call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                        angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                        k_bonds, k_angles, k_dihedrals, q2, e_minus_h)

                geometry_mod(a,x) = geometry_mod(a,x) + h

                dx = (e_plus_h-e_minus_h)/(2*h)

                gradient(i) = dx

                i = i+1

            enddo

        enddo


    end subroutine get_gradient

    subroutine get_hessian(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, hessian)

        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: hessian(((n_atoms*3+1)*n_atoms*3)/2)
        integer :: a, b, x, y, i
        real(8) :: h, e_plus_h, e_minus_h, dx2

        i = 1

        do a=1, n_atoms

            do x=1, 3

                do b=1, n_atoms

                    do y=1, 3

                    if (b > a) then

                        call get_hessian_abxy(n_atoms, n_core_atoms, geometry, bonding_partner, &
                                             ideal_bonds, angle_partner, ideal_angles, & 
                                             dihedral_partner, ideal_dihedrals, k_bonds, k_angles, &
                                             k_dihedrals, q2, a,b,x,y,dx2)

                        hessian(i) = dx2

                        i = i+1

                    else if (b == a) then

                        if (y > x) then

                        call get_hessian_abxy(n_atoms, n_core_atoms, geometry, bonding_partner, &
                                             ideal_bonds, angle_partner, ideal_angles, & 
                                             dihedral_partner, ideal_dihedrals, k_bonds, k_angles, &
                                             k_dihedrals, q2, a,b,x,y,dx2)
                        hessian(i) = dx2

                        i = i+1

                        else if (y == x) then

                        call get_hessian_aaxx(n_atoms, n_core_atoms, geometry, bonding_partner, &
                                             ideal_bonds, angle_partner, ideal_angles, & 
                                             dihedral_partner, ideal_dihedrals, k_bonds, k_angles, &
                                             k_dihedrals, q2, a,x,dx2)
                        hessian(i) = dx2

                        i = i+1

                        else

                            continue

                        endif

                    else

                        continue

                    endif
                
                    

                    enddo

                enddo

            enddo

        enddo


    end subroutine get_hessian

    subroutine get_hessian_abxy(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
                    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, a,b,x,y,hessian_abxy)

        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:),a,b,x,y
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: hessian_abxy
        real(8):: geometry_mod(n_atoms,3)
        real(8) :: h, e_plus_plus_h, e_plus_minus_h, e_minus_plus_h, e_minus_minus_h

        h=0.001_wp

        geometry_mod = geometry

        geometry_mod(a,x) = geometry_mod(a,x) + h

        geometry_mod(b,y) = geometry_mod(b,y) + h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_plus_plus_h)

        geometry_mod(b,y) = geometry_mod(b,y) - 2*h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_plus_minus_h)

        geometry_mod(a,x) = geometry_mod(a,x) - 2*h

        geometry_mod(b,y) = geometry_mod(b,y) + 2*h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_minus_plus_h)

        geometry_mod(b,y) = geometry_mod(b,y) - 2*h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_minus_minus_h)

        hessian_abxy = (e_plus_plus_h-e_plus_minus_h-e_minus_plus_h+e_minus_minus_h)/(4*h**2)

    end subroutine get_hessian_abxy


    subroutine get_hessian_aaxx(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
                    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, a,x, hessian_aaxx)

        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:),a,x
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: hessian_aaxx
        real(8):: geometry_mod(n_atoms,3)
        real(8) :: h, e_plus_h, e_minus_h, e

        h=0.001_wp

        geometry_mod = geometry

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e)

        geometry_mod(a,x) = geometry_mod(a,x) + h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_plus_h)

        geometry_mod(a,x) = geometry_mod(a,x) - 2*h

        call get_energy(n_atoms, n_core_atoms, geometry_mod, bonding_partner, ideal_bonds, & 
                angle_partner, ideal_angles, dihedral_partner, ideal_dihedrals, & 
                k_bonds, k_angles, k_dihedrals, q2, e_minus_h)

        hessian_aaxx = (e_plus_h+e_minus_h-2*e)/(h**2)

    end subroutine get_hessian_aaxx

    subroutine get_energy(n_atoms, n_core_atoms, geometry, bonding_partner, ideal_bonds, angle_partner, ideal_angles, &
    dihedral_partner, ideal_dihedrals, k_bonds, k_angles, k_dihedrals, q2, energy)
        implicit none
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), ideal_angles(:), ideal_dihedrals(:)
        integer, intent(in) ::  n_atoms, n_core_atoms, bonding_partner(:, :), angle_partner(:, :), dihedral_partner(:,:)
        real(8), intent(in) :: k_bonds, k_angles, k_dihedrals, q2
        real(8), intent(out) :: energy
        integer :: a, x

        real(8) :: E_bond, E_angle, E_dihedral, E_rep

        call bond_attraction(geometry, bonding_partner, ideal_bonds, k_bonds, E_bond)

        call angle_attraction(geometry, angle_partner, ideal_angles, k_angles, E_angle)
        
        call dihedral_attraction(geometry, dihedral_partner, ideal_dihedrals, k_dihedrals, E_dihedral)

        call repulsion(geometry, n_atoms, n_core_atoms, q2, E_rep)

        energy = E_bond + E_angle + E_dihedral + E_rep

    end subroutine get_energy

     subroutine repulsion(geometry, n_atoms, n_core_atoms, q2, E_rep)
        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), q2
        integer, intent(in) :: n_atoms, n_core_atoms
        real(8), intent(out) :: E_rep
        integer :: a, b

        real(8) :: d_real, eps

        E_rep = 0.0_wp

        eps = 0.001_wp

        do a=1, n_atoms

            do b=1, n_atoms

            if (b > a) then

                call get_distance(geometry, a, b, d_real)

                E_rep = E_rep + q2/(d_real+eps)

            endif
            enddo

        enddo

    end subroutine repulsion

    subroutine bond_attraction(geometry, bonding_partner, ideal_bonds, k_bonds, E_bond)
        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_bonds(:), k_bonds
        integer, intent(in) :: bonding_partner(:,:)
        real(8), intent(out) :: E_bond
        integer :: i, a, b
        real(8) :: d_ideal, d_real

        E_bond = 0.0_wp

        do i=1, size(ideal_bonds)

            a = bonding_partner(i,1)

            b = bonding_partner(i,2)

            d_ideal = ideal_bonds(i)

            call get_distance(geometry, a, b, d_real)

            E_bond = E_bond + k_bonds*(d_ideal-d_real)**2

        enddo

    end subroutine bond_attraction

    subroutine angle_attraction(geometry, angle_partner, ideal_angles, k_angles, E_angle)
        implicit none
        intrinsic             :: selected_real_kind
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_angles(:), k_angles
        integer, intent(in) :: angle_partner(:,:)
        real(8), intent(out) :: E_angle
        integer :: i, a, b, c
        real(8) :: theta_ideal, theta_real

        E_angle = 0.0_wp

        do i=1, size(ideal_angles)

            a = angle_partner(i,1)

            b = angle_partner(i,2)

            c = angle_partner(i,3)

            theta_ideal = ideal_angles(i)

            call get_angle(geometry, a, b, c,  theta_real)

            E_angle = E_angle + k_angles*(theta_ideal-theta_real)**2

        enddo

    end subroutine angle_attraction

    subroutine dihedral_attraction(geometry, dihedral_partner, ideal_dihedrals, k_dihedrals, E_dihedral)
        implicit none
        intrinsic             :: selected_real_kind, sin, cos
        integer, parameter    :: wp = selected_real_kind(15)
        real(8), intent(in) :: geometry(:, :), ideal_dihedrals(:), k_dihedrals
        integer, intent(in) :: dihedral_partner(:,:)
        real(8), intent(out) :: E_dihedral
        integer :: i, a, b, c, d
        real(8) :: phi_ideal, phi_real

        E_dihedral = 0.0_wp

        do i=1, size(ideal_dihedrals)

            a = dihedral_partner(i,1)

            b = dihedral_partner(i,2)

            c = dihedral_partner(i,3)

            d = dihedral_partner(i,4)

            phi_ideal = ideal_dihedrals(i)

            call get_dihedral(geometry, a, b, c, d, phi_real)

            E_dihedral = E_dihedral + k_dihedrals*(sin(phi_ideal)-sin(phi_real))**2 + k_dihedrals*(cos(phi_ideal)-cos(phi_real))**2

        enddo

    end subroutine dihedral_attraction

    subroutine get_distance(geometry, a, b, d)

        real(8), intent(in) :: geometry(:, :)

        integer, intent(in) :: a, b

        real(8), intent(out) :: d

        d = sqrt((geometry(a,1)-geometry(b,1))**2+(geometry(a,2)-geometry(b,2))**2+(geometry(a,3)-geometry(b,3))**2)

    end subroutine get_distance

    subroutine get_angle(geometry, a, b, c, theta)

        intrinsic :: dot_product, atan

        real(8), intent(in) :: geometry(:, :)

        integer, intent(in) :: a, b, c

        real(8), intent(out) :: theta
        real(8),  parameter :: pi  = 4 * atan (1.0_8)
        real(8) :: r_ab(3), r_cb(3), cos_theta, sin_theta, cross(3)

        r_ab = (/ geometry(a,1)-geometry(b,1), geometry(a,2)-geometry(b,2), geometry(a,3)-geometry(b,3) /)

        r_cb = (/ geometry(c,1)-geometry(b,1), geometry(c,2)-geometry(b,2), geometry(c,3)-geometry(b,3) /)

        cos_theta = dot_product(r_ab, r_cb)

        cross(1) = r_ab(2) * r_cb(3) - r_ab(3) * r_cb(2)
        cross(2) = r_ab(3) * r_cb(1) - r_ab(1) * r_cb(3)
        cross(3) = r_ab(1) * r_cb(2) - r_ab(2) * r_cb(1)
        sin_theta = sqrt(cross(1)**2+cross(2)**2+cross(3)**2)

        theta = atan(sin_theta, cos_theta)

    end subroutine get_angle

    subroutine get_dihedral(geometry, a, b, c, d, phi)

        intrinsic :: dot_product, atan

        real(8), intent(in) :: geometry(:, :)

        integer, intent(in) :: a, b, c, d

        real(8), intent(out) :: phi
        real(8),  parameter :: pi  = 4 * atan (1.0_8)
        real(8) :: r_ab(3), r_cb(3), r_dc(3), r_cb_norm(3), v(3), w(3), x, y, cross(3), dot_bacb, dot_dccb

        r_ab = (/ geometry(a,1)-geometry(b,1), geometry(a,2)-geometry(b,2), geometry(a,3)-geometry(b,3) /)

        r_cb = (/ geometry(c,1)-geometry(b,1), geometry(c,2)-geometry(b,2), geometry(c,3)-geometry(b,3) /)
        
        r_dc = (/ geometry(d,1)-geometry(c,1), geometry(d,2)-geometry(c,2), geometry(d,3)-geometry(c,3) /)

        r_cb_norm = r_cb/sqrt(r_cb(1)**2+r_cb(2)**2+r_cb(3)**2)

        dot_bacb = dot_product(r_ab, r_cb_norm)

        dot_dccb = dot_product(r_dc, r_cb_norm)

        v = (/ r_ab(1) - dot_bacb*r_cb_norm(1), r_ab(2) - dot_bacb*r_cb_norm(2), r_ab(3) - dot_bacb*r_cb_norm(3) /)

        w = (/ r_dc(1) - dot_dccb*r_cb_norm(1), r_dc(2) - dot_dccb*r_cb_norm(2), r_dc(3) - dot_dccb*r_cb_norm(3) /)

        x = dot_product(v, w)


        cross(1) = r_cb_norm(2) * v(3) - r_cb_norm(3) * v(2)
        cross(2) = r_cb_norm(3) * v(1) - r_cb_norm(1) * v(3)
        cross(3) = r_cb_norm(1) * v(2) - r_cb_norm(2) * v(1)

        y = dot_product(cross, w)

        phi = atan(y, x)
        
    end subroutine get_dihedral

end module derivatives



