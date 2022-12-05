module derivatives

    implicit none

contains

    subroutine get_derivatives( geometry, atoms, cn_matrix, matrix_atoms, ia_atoms, k, q, gradient, hessian)

        implicit none

        intrinsic :: selected_real_kind, size
        
        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :)
        integer, intent(in) ::  cn_matrix(:, :),atoms(:), matrix_atoms(:), ia_atoms(:)
        real(wp), intent(in) :: k, q
        real(8), intent(out) :: gradient(size(matrix_atoms)*3), hessian(((size(matrix_atoms)*3+1)*size(matrix_atoms)*3)/2)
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

        call get_analytical_gradient(geometry, atoms, cn_matrix, matrix_atoms, ia_atoms, r_cov, eps, k, q, gradient)

        call get_analytical_hessian(geometry, atoms, cn_matrix, matrix_atoms, ia_atoms, r_cov, eps, k, q, hessian)
        
    end subroutine get_derivatives

    subroutine  get_analytical_gradient(geometry, atoms, cn_matrix, matrix_atoms, ia_atoms, r_cov, eps, k, q, gradient)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: cn_matrix(:, :), atoms(:) , matrix_atoms(:), ia_atoms(:)  
        real(wp), intent(out) :: gradient(size(matrix_atoms)*3)
        integer :: i, j, a, x, b, matrix_atom_element, interacting_atom_element, bond(2)
        real(wp) :: R_ab, x_ab, d_ideal, xth_gradient, qterm
        logical :: bond_in_bonds

        do i = 1, size(matrix_atoms)

            a = matrix_atoms(i)

            matrix_atom_element = atoms(a)

            do x = 1, 3

                xth_gradient = 0.0_wp

                do j = 1, size(ia_atoms)

                    b = ia_atoms(j)

                    if (a /= b) then

                        interacting_atom_element = atoms(b)

                        if (a > b) then
                            bond = (/b, a /)
                        else if (a < b) then
                            bond =  (/a, b /)
                        else
                            continue
                        endif

                        call vector_distance(geometry(a,:), geometry(b,:), R_ab)

                        x_ab = geometry(a,x) - geometry(b,x)

                        call check_if_bond_in_bonds(bond, cn_matrix, bond_in_bonds)

                        if (bond_in_bonds .eqv. .true.) then

                            d_ideal = r_cov(matrix_atom_element) + r_cov(interacting_atom_element)

                            xth_gradient =  xth_gradient - 2*k*x_ab*(d_ideal-R_ab)/(R_ab+eps)

                        endif

                        qterm = x_ab/(R_ab+eps)**3

                        xth_gradient = xth_gradient - q*qterm
                    endif     
                end do

                gradient((i-1)*3+x) = xth_gradient

            end do
        end do

    end subroutine get_analytical_gradient

    
    subroutine  get_analytical_hessian(geometry, atoms, cn_matrix, matrix_atoms, ia_atoms, r_cov, eps, k, q, hessian)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: cn_matrix(:, :), atoms(:) , matrix_atoms(:), ia_atoms(:)  
        real(wp), intent(out) :: hessian(((size(matrix_atoms)*3+1)*size(matrix_atoms)*3)/2)
        !real(wp), intent(out) :: hessian(171)
        integer :: i, j, n, a, x, y, b
        real(wp) :: matrix_element, summe 

        n = 1

        summe = 0.0_wp

        do i = 1, size(matrix_atoms)

            a = matrix_atoms(i)

            do x = 1, 3

                do j = 1, size(matrix_atoms)

                    b = matrix_atoms(j)

                    if (b >= a) then

                        do y = 1, 3

                            matrix_element = 0.0_wp

                            if (a == b) then

                                if (x == y) then

                                    call get_hessian_aaxx(a, x, geometry, atoms, cn_matrix, ia_atoms, r_cov, eps, &
                                                            k, q, matrix_element)

                                    hessian(n) = matrix_element

                                    n = n + 1

                                else if (y > x) then 

                                    call get_hessian_aaxy(a, x, y, geometry, atoms, cn_matrix, ia_atoms, r_cov, &
                                                            eps, k, q, matrix_element)

                                    hessian(n) = matrix_element

                                    n = n + 1

                                endif

                            else if (a /= b) then

                                if (x == y) then

                                    call get_hessian_abxx(a, b, x, geometry, atoms, cn_matrix, r_cov, eps, k, q, matrix_element)

                                    hessian(n) = matrix_element

                                    n = n + 1

                                else if (y /= x) then

                                    call get_hessian_abxy(a, b, x, y, geometry, atoms, cn_matrix, r_cov, eps, k, q, matrix_element)

                                    hessian(n) = matrix_element

                                    n = n + 1

                                endif

                            endif

                        end do

                    endif

                end do

            end do

        end do

    end subroutine get_analytical_hessian

    subroutine  get_hessian_aaxx(a, x, geometry, atoms, cn_matrix, ia_atoms, r_cov, eps, k, q, matrix_element)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: a, x, cn_matrix(:, :), atoms(:), ia_atoms(:)  
        real(wp), intent(out) :: matrix_element
        integer ::  b, i, matrix_atom_element, interacting_atom_element, bond(2)
        real(wp) :: R_ab, x_ab, d_ideal, term1, term2, term3, qterm1, qterm2
        logical :: bond_in_bonds

        matrix_element = 0.0_wp

        matrix_atom_element = atoms(a)

        do i = 1, size(ia_atoms)

            b = ia_atoms(i)

            if (a /= b ) then

                if (a > b) then
                    bond = (/b, a /)

                else if (a < b) then

                    bond =  (/a, b /)

                else
                    continue

                endif

                interacting_atom_element = atoms(b)

                call vector_distance(geometry(a,:), geometry(b,:), R_ab)

                x_ab = geometry(a,x) - geometry(b,x)

                call check_if_bond_in_bonds(bond, cn_matrix, bond_in_bonds)

                if (bond_in_bonds .eqv. .true.) then

                    d_ideal = r_cov(matrix_atom_element) + r_cov(interacting_atom_element)

                    term1 = (2*x_ab**2*(d_ideal-R_ab))/(R_ab+eps)**3

                    term2 = (2*x_ab**2)/(R_ab+eps)**2

                    term3 = (2*(d_ideal-R_ab))/(R_ab+eps)

                    matrix_element =  matrix_element + k*(term1+term2-term3)

                endif

                qterm1 = 3*x_ab**2/(R_ab+eps)**5

                qterm2 = 1/(R_ab+eps)**3

                matrix_element =  matrix_element + q*(qterm1-qterm2)

            endif

        end do

    end subroutine get_hessian_aaxx


    subroutine  get_hessian_aaxy(a, x, y, geometry, atoms, cn_matrix, ia_atoms, r_cov, eps, k, q, matrix_element)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: a, x, y, cn_matrix(:, :), atoms(:), ia_atoms(:)  
        real(wp), intent(out) :: matrix_element
        integer ::  b, i, matrix_atom_element, interacting_atom_element, bond(2)
        real(wp) :: R_ab, x_ab, y_ab, d_ideal, term1, term2, qterm
        logical :: bond_in_bonds

        matrix_element = 0.0_wp

        matrix_atom_element = atoms(a)

        do i = 1, size(ia_atoms)

            b = ia_atoms(i)

            if (a /= b ) then

                if (a > b) then
                    bond = (/b, a /)

                else if (a < b) then

                    bond =  (/a, b /)

                else
                    continue

                endif

                interacting_atom_element = atoms(b)

                call vector_distance(geometry(a,:), geometry(b,:), R_ab)

                x_ab = geometry(a,x) - geometry(b,x)

                y_ab = geometry(a,y) - geometry(b,y)

                call check_if_bond_in_bonds(bond, cn_matrix, bond_in_bonds)

                if (bond_in_bonds .eqv. .true.) then

                    d_ideal = r_cov(matrix_atom_element) + r_cov(interacting_atom_element)

                    term1 = (2*x_ab*y_ab*(d_ideal-R_ab))/(R_ab+eps)**3

                    term2 = (2*x_ab*y_ab)/(R_ab+eps)**2

                    matrix_element =  matrix_element + k*(term1+term2)

                endif

                qterm = (3*x_ab*y_ab)/(R_ab+eps)**5

                matrix_element =  matrix_element + q*(qterm)

            endif

        end do
     
    end subroutine get_hessian_aaxy

    subroutine  get_hessian_abxx(a, b, x, geometry, atoms, cn_matrix, r_cov, eps, k, q, matrix_element)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: a, b, x,  cn_matrix(:, :), atoms(:)
        real(wp), intent(out) :: matrix_element
        integer ::  y, z, matrix_atom_element, interacting_atom_element, bond(2)
        real(wp) :: R_ab, x_ab, y_ab, z_ab, d_ideal, term1, term2, term3, qterm
        logical :: bond_in_bonds

        if (x == 1) then
            y = 2
            z = 3
        else if (x == 2) then
            y = 1
            z = 3
        
        else
            y = 1
            z = 2

        endif

        matrix_element = 0.0_wp

        matrix_atom_element = atoms(a)

        bond =  (/a, b /)

        interacting_atom_element = atoms(b)

        call vector_distance(geometry(a,:), geometry(b,:), R_ab)

        x_ab = geometry(a,x) - geometry(b,x)

        y_ab = geometry(a,y) - geometry(b,y)

        z_ab = geometry(a,z) - geometry(b,z)

        call check_if_bond_in_bonds(bond, cn_matrix, bond_in_bonds)

        if (bond_in_bonds .eqv. .true.) then

            d_ideal = r_cov(matrix_atom_element) + r_cov(interacting_atom_element)

            term1 = (2*x_ab**2*(d_ideal-R_ab))/(R_ab+eps)**3

            term2 = (2*x_ab**2)/(R_ab+eps)**2

            term3 = (2*(d_ideal-R_ab))/(R_ab+eps)

            matrix_element =  matrix_element + k*(-term1-term2+term3)

        endif

        qterm = (-2*x_ab**2+y_ab**2+z_ab**2)/(R_ab+eps)**5

        matrix_element =  matrix_element + q*(qterm)
     
    end subroutine get_hessian_abxx


    subroutine  get_hessian_abxy(a, b, x, y, geometry, atoms, cn_matrix, r_cov, eps, k, q, matrix_element)

        implicit none

        intrinsic :: selected_real_kind, size

        integer, parameter :: wp = selected_real_kind(15)
        real(wp), intent(in) :: geometry(:, :), r_cov(:), eps,k, q
        integer, intent(in) :: a, b, x,y, cn_matrix(:, :), atoms(:)
        real(wp), intent(out) :: matrix_element
        integer ::  matrix_atom_element, interacting_atom_element, bond(2)
        real(wp) :: R_ab, x_ab, y_ab, d_ideal, term1, term2, qterm
        logical :: bond_in_bonds

        matrix_element = 0.0_wp

        matrix_atom_element = atoms(a)

        bond =  (/a, b /)

        interacting_atom_element = atoms(b)

        call vector_distance(geometry(a,:), geometry(b,:), R_ab)

        x_ab = geometry(a,x) - geometry(b,x)

        y_ab = geometry(a,y) - geometry(b,y)

        call check_if_bond_in_bonds(bond, cn_matrix, bond_in_bonds)

        if (bond_in_bonds .eqv. .true.) then

            d_ideal = r_cov(matrix_atom_element) + r_cov(interacting_atom_element)

            term1 = (2*x_ab*y_ab*(d_ideal-R_ab))/(R_ab+eps)**3

            term2 = (2*x_ab*y_ab/(R_ab+eps)**2)

            matrix_element =  matrix_element + k*(-term1-term2)

        endif

        qterm = (3*x_ab*y_ab)/(R_ab+eps)**5

        matrix_element =  matrix_element + q*(-qterm)
     
    end subroutine get_hessian_abxy

    

    subroutine vector_distance(vector1, vector2, distance)
        intrinsic :: selected_real_kind, size, sqrt

        integer, parameter :: wp = selected_real_kind(15)
        real(8), intent(in) :: vector1(:), vector2(:)
        real(8), intent(out) :: distance
        real(8) :: summed_quadratic_elements
        integer :: i

        summed_quadratic_elements = 0.0_wp

        do i = 1, 3
         summed_quadratic_elements = summed_quadratic_elements + (vector1(i) - vector2(i))**2
        end do

        distance = sqrt(summed_quadratic_elements)

    end subroutine vector_distance

    subroutine check_if_bond_in_bonds(bond, cn_matrix, bool)

        intrinsic :: selected_real_kind

        integer, parameter :: wp = selected_real_kind(15)
        integer, intent(in) :: bond(:), cn_matrix(:,:)
        logical, intent(out) :: bool
        integer :: i, a,b

        a = bond(1)

        b = bond(2)

        bool = .false.

        do i = 1, size(cn_matrix)
            if (cn_matrix(a, b) == (1)) then
                bool = .true.
                exit
            end if
        end do

    end subroutine check_if_bond_in_bonds


end module derivatives





