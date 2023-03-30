module bond_order_detection
implicit none
public :: get_best_bo_matrix
integer, parameter :: wp = selected_real_kind(15)
integer, parameter :: valence_electrons(118) = (/ 1, 2, &
                    1, 2, 3, 4, 5, 6, 7, 8, &
                    1, 2, 3, 4, 5, 6, 7, 8, &
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, &
                    3, 4, 5, 6, 7, 8, &
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, &
                    3, 4, 5, 6, 7, 8, &
                    1, 2, &
                    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, &
                    4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 8, & 
                    1, 2, &
                    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, &
                    4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 8 /)
contains

subroutine get_best_bo_matrix(n_atoms, cn_matrix, cn, atoms, all_possible_valences, best_bo_matrix)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: cn_matrix(:,:)
    integer, intent(in) :: cn(:)
    integer, intent(in) :: all_possible_valences(:,:)
    integer, intent(in) :: atoms(:)
    integer, intent(out) :: best_bo_matrix(n_atoms,n_atoms)
    integer :: bo_matrix(n_atoms,n_atoms)
    integer :: bo_charge, energy
    integer :: best_bo_charge, best_energy
    integer :: i, j, k

    do i=1, size(all_possible_valences, dim=2)

        call get_bo_matrix_for_valence(n_atoms, atoms, cn_matrix, cn, all_possible_valences(:,i), bo_matrix, bo_charge, energy)

        if (i == 1) then
            best_bo_matrix = bo_matrix
            best_bo_charge = bo_charge
            best_energy = energy
        
        else
            if (energy > best_energy .and. bo_charge < best_bo_charge) then
                best_bo_charge = bo_charge
                best_energy = energy
                best_bo_matrix = bo_matrix

            else if (energy == best_energy .and. bo_charge == best_bo_charge) then
                do j=1, n_atoms
                    do k=1, n_atoms
                        if (k > j .and. bo_matrix(j,k) > best_bo_matrix(j,k)) then
                            best_bo_matrix(j,k) = bo_matrix(j,k)
                            best_bo_matrix(k,j) = bo_matrix(k,j)
                        endif
                    enddo
                enddo
            endif
        endif
    enddo

end subroutine get_best_bo_matrix

subroutine get_bo_matrix_for_valence(n_atoms, atoms, cn_matrix, cn, valences, best_bo_matrix, best_bo_charge, best_energy)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: cn_matrix(:,:)
    integer, intent(in) :: cn(:)
    integer, intent(in) :: valences(:)
    integer, intent(in) :: atoms(:)
    integer, intent(out) :: best_bo_matrix(:,:)
    integer, intent(out) :: best_bo_charge
    integer, intent(out) :: best_energy
    integer :: bo_matrix(n_atoms,n_atoms)
    integer :: unsaturated_atoms(n_atoms), degree_unsaturation(n_atoms), unsaturated_bond_matrix(n_atoms,n_atoms)
    integer :: i, j, k, l, n_bonds
    integer, allocatable :: unsaturated_bonds(:,:)
    integer, allocatable :: combinations(:,:,:)
    integer, allocatable :: pairs(:,:)
    integer :: energy, sum_abs_charge, abs_sum_charge, bo_charge
    logical :: healthy

    best_bo_matrix = cn_matrix

    call get_total_charge(n_atoms, atoms, cn_matrix, energy, sum_abs_charge, abs_sum_charge)

    best_energy = energy

    best_bo_charge = sum_abs_charge

    call get_unsaturated_atoms(n_atoms, valences, cn, unsaturated_atoms, degree_unsaturation)

    call get_unsaturated_bond_matrix(n_atoms, cn_matrix, unsaturated_atoms, unsaturated_bond_matrix, n_bonds)

    if (n_bonds == 0) then
        return
    endif
    
    allocate(unsaturated_bonds(2,n_bonds))

    call get_unsaturated_bonds(unsaturated_bond_matrix, unsaturated_bonds)

    k = count(unsaturated_atoms == 1)/2

    if (k == 0) then
        return
    endif 

    allocate(combinations(2, k, n_bonds))

    call get_combinations(n_atoms, unsaturated_bonds, n_bonds, k, combinations)

    allocate(pairs(2,k))

    do i=1, n_bonds

        pairs = combinations(:,:,i)

        call get_bo_matrix(n_atoms, cn_matrix, unsaturated_atoms, degree_unsaturation, valences, & 
                            pairs, bo_matrix)

        call get_total_charge(n_atoms, atoms, bo_matrix, energy, sum_abs_charge, abs_sum_charge)

        call check_valence(bo_matrix, valences, healthy)

        if (energy > best_energy .and. sum_abs_charge < best_bo_charge .and. healthy) then
            best_bo_charge = sum_abs_charge
            best_energy = energy
            best_bo_matrix = bo_matrix

        else if (energy == best_energy .and. sum_abs_charge == best_bo_charge .and. healthy) then
            do j=1, n_atoms
                do k=1, n_atoms
                    if (k > j .and. bo_matrix(j,k) > best_bo_matrix(j,k)) then
                        best_bo_matrix(j,k) = bo_matrix(j,k)
                        best_bo_matrix(k,j) = bo_matrix(k,j)
                    endif
                enddo
            enddo
        endif
    enddo

end subroutine get_bo_matrix_for_valence

subroutine get_bo_matrix(n_atoms, cn_matrix, given_unsaturated_atoms, given_degree_unsaturation, valences, & 
                            starting_pairs, bo_matrix)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: cn_matrix(:,:)
    integer, intent(in) :: given_unsaturated_atoms(:)
    integer, intent(in) :: given_degree_unsaturation(:)
    integer, intent(in) :: valences(:)
    integer, intent(in) :: starting_pairs(:,:)
    integer, intent(out) :: bo_matrix(:,:)
    integer :: i, j, k, l, n_bonds, n_combi
    integer, allocatable :: combinations(:,:,:)
    integer, allocatable :: unsaturated_bonds(:,:)
    integer :: old_degree_unsaturation(n_atoms)
    integer :: current_valences(n_atoms)
    integer :: unsaturated_bond_matrix(n_atoms,n_atoms)
    integer :: current_valence
    integer :: flag
    integer, allocatable :: pairs(:,:), unsaturated_atoms(:), degree_unsaturation(:)

    bo_matrix = cn_matrix

    old_degree_unsaturation = 0

    flag = 0

    allocate(pairs(2,size(starting_pairs, dim=2)))

    pairs = starting_pairs

    allocate(unsaturated_atoms(n_atoms))
    
    unsaturated_atoms = given_unsaturated_atoms

    allocate(degree_unsaturation(n_atoms))

    degree_unsaturation = given_degree_unsaturation

    do while (flag==0)

        flag = 1  

        do j = 1, n_atoms
            if (old_degree_unsaturation(j) /= degree_unsaturation(j)) then
                flag = 0
                exit
            endif
        enddo

        if (flag == 1) then
            exit
        endif

        do i = 1, size(pairs, dim=2)
            if (pairs(1,i) /= 0 .and. pairs(2,i) /= 0) then
                bo_matrix(pairs(1,i), pairs(2,i)) = bo_matrix(pairs(1,i), pairs(2,i)) + 1
                bo_matrix(pairs(2,i), pairs(1,i)) = bo_matrix(pairs(2,i), pairs(1,i)) + 1
            endif 
        enddo

        deallocate(pairs)

        current_valences = 0

        do i=1, size(bo_matrix,dim=2)
            current_valences(i) = sum(bo_matrix(:,i))
        enddo
           
        old_degree_unsaturation = degree_unsaturation

        call get_unsaturated_atoms(n_atoms, valences, current_valences, unsaturated_atoms, degree_unsaturation)
        call get_unsaturated_bond_matrix(n_atoms, cn_matrix, unsaturated_atoms, unsaturated_bond_matrix, n_bonds)

        if (n_bonds == 0) then
            return
        endif

        allocate(unsaturated_bonds(2,n_bonds))
        call get_unsaturated_bonds(unsaturated_bond_matrix, unsaturated_bonds)

        k = count(unsaturated_atoms == 1)/2

        if (k == 0) then
            return
        endif

        allocate(pairs(2,k))

        call get_matching(n_atoms, 1, unsaturated_bonds, k, pairs)

        deallocate(unsaturated_bonds)
    enddo

end subroutine get_bo_matrix

subroutine get_combinations(n_atoms, bonds, n_bonds, k, combinations)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: n_bonds
    integer, intent(in) :: k
    integer, intent(in) :: bonds(:,:)
    integer, intent(out) :: combinations(:,:,:)
    integer :: i
    integer :: matching(2,k)

    do i=1, n_bonds
        call get_matching(n_atoms, i, bonds, k, matching)
        combinations(:,:,i) = matching
    enddo

end subroutine get_combinations

subroutine get_next_edge(start, bonds, visited, next_bond, found)
    integer, dimension(2), intent(in) :: start
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(in) :: visited
    integer, dimension(2), intent(out) :: next_bond
    integer, dimension(2) :: trial_bond
    logical, intent(out) :: found
    integer :: i, j

    found = .false.

    next_bond = 0

    do i = 1, size(bonds, dim=2)
        trial_bond = bonds(:,i)
        if (start(1) == trial_bond(1) .and. start(2) /= trial_bond(2) .and. visited(trial_bond(2)) == 0) then
            do j = 1, size(bonds, dim=2)
                next_bond = bonds(:,j)
                if (next_bond(1) == trial_bond(2) .or. next_bond(2) == trial_bond(2)) then
                    if (visited(next_bond(1)) == 0 .and. visited(next_bond(2)) == 0) then
                        found = .true.
                        return
                    end if
                end if
            end do
        else if (start(1) == trial_bond(2) .and. start(2) /= trial_bond(1) .and. visited(trial_bond(1)) == 0) then
            do j = 1, size(bonds, dim=2)
                next_bond = bonds(:,j)
                if (next_bond(1) == trial_bond(1) .or. next_bond(2) == trial_bond(1)) then
                    if (visited(next_bond(1)) == 0 .and. visited(next_bond(2)) == 0) then
                        found = .true.
                        return
                    end if
                end if
            end do
        else if (start(2) == trial_bond(1) .and. start(1) /= trial_bond(2) .and. visited(trial_bond(2)) == 0) then
            do j = 1, size(bonds, dim=2)
                next_bond = bonds(:,j)
                if (next_bond(1) == trial_bond(2) .or. next_bond(2) == trial_bond(2)) then
                    if (visited(next_bond(1)) == 0 .and. visited(next_bond(2)) == 0) then
                        found = .true.
                        return
                    end if
                end if
            end do
        else if (start(2) == trial_bond(2) .and. start(1) /= trial_bond(1) .and. visited(trial_bond(1)) == 0) then
            do j = 1, size(bonds, dim=2)
                next_bond = bonds(:,j)
                if (next_bond(1) == trial_bond(1) .or. next_bond(2) == trial_bond(1)) then
                    if (visited(next_bond(1)) == 0 .and. visited(next_bond(2)) == 0) then
                        found = .true.
                        return
                    end if
                end if
            end do
        endif
    end do
end subroutine get_next_edge

subroutine get_random_edge(bonds, visited, random_bond, found)
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(in) :: visited
    integer, dimension(2), intent(out) :: random_bond
    logical, intent(out) :: found
    integer :: i, j

    found = .false.
    random_bond = 0

    do i=1, size(bonds, dim=2)
        if (visited(bonds(1,i)) == 0 .and. visited(bonds(2,i)) == 0) then
            random_bond = bonds(:,i)
            found = .true.
            return
        end if
    enddo
end subroutine get_random_edge

subroutine get_matching(n_atoms, start_bond_id, bonds, k, matching)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: start_bond_id
    integer, intent(in) :: k
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:,:), intent(out) :: matching
    integer, dimension(:) :: visited(n_atoms)
    integer, dimension(2) :: next_bond, random_bond, last_bond
    logical :: found
    integer :: i

    matching = 0
    visited = 0

    next_bond = bonds(:,start_bond_id)

    matching(:,1) = next_bond

    visited(next_bond(1)) = 1

    visited(next_bond(2)) = 1

    if (k == 1) then
        return
    end if

    do i=2, k

        last_bond = next_bond

        next_bond = 0
        
        call get_next_edge(last_bond, bonds, visited, next_bond, found)

        if (.not. found) then
            call get_random_edge(bonds, visited, random_bond, found)

            if (found) then
                
                next_bond = random_bond
            else
                return
            end if
        end if

        visited(next_bond(1)) = 1

        visited(next_bond(2)) = 1

        matching(:,i) = next_bond

    enddo

end subroutine get_matching



subroutine get_total_charge(n_atoms, atoms, bo_matrix, energy, sum_abs_charge, abs_sum_charge)
    integer, intent(in) :: n_atoms
    integer, intent(in) :: bo_matrix(:,:)
    integer, intent(in) :: atoms(:)
    integer, intent(out) :: energy, sum_abs_charge, abs_sum_charge
    integer :: current_valences(n_atoms)
    integer :: current_valence,sum_charge
    integer :: i, j, k, l, q
    
    current_valences = 0
    energy = 0 
    do k = 1, n_atoms
        current_valence = 0
        do l = 1, n_atoms
            current_valence = current_valence + bo_matrix(k,l)
            energy = energy + bo_matrix(k,l)
        enddo
        current_valences(k) = current_valence
    enddo

    sum_abs_charge = 0
    sum_charge = 0

    do i=1, n_atoms
        call get_atomic_charge(atoms(i), current_valences(i), q)
        sum_abs_charge = sum_abs_charge + abs(q)
        sum_charge = sum_charge + q
    enddo
    
    abs_sum_charge = abs(sum_charge)

end subroutine get_total_charge

subroutine get_atomic_charge(atom, current_valence, charge)
    integer, intent(in) :: atom
    integer, intent(in) :: current_valence
    integer, intent(out) :: charge
    integer :: i

    if (atom == 1) then
        charge = 1 - current_valence
    else if (atom == 5) then
        charge = 3 - current_valence
    else if (atom == 15 .and. current_valence==5) then
        charge = 0
    else if (atom == 16 .and. current_valence==6) then
        charge = 0
    else if (current_valence /= 0) then
        charge = valence_electrons(atom) - current_valence
    else
        charge = 0
    endif

end subroutine get_atomic_charge


subroutine get_unsaturated_atoms(n_atoms, valences, current_valences, unsaturated_atoms, degree_unsaturation)
    integer :: n_atoms
    integer, intent(in) :: valences(:)
    integer, intent(in) :: current_valences(:)
    integer :: i, j, k, l, atomic_valence, current_valence
    integer, intent(out) :: unsaturated_atoms(n_atoms), degree_unsaturation(n_atoms)

    unsaturated_atoms = 0
    degree_unsaturation = 0

    do i=1, n_atoms

        atomic_valence = valences(i)

        current_valence = current_valences(i)

        if (atomic_valence > current_valence) then
                unsaturated_atoms(i) = 1
                degree_unsaturation(i) = atomic_valence - current_valence
        endif
    enddo

end subroutine get_unsaturated_atoms

subroutine get_unsaturated_bond_matrix(n_atoms, cn_matrix, unsaturated_atoms, unsaturated_bond_matrix, n_bonds)
    integer :: n_atoms
    integer, intent(in) :: cn_matrix(:,:)
    integer, intent(in) :: unsaturated_atoms(:)
    integer :: i, j, k, l
    integer, intent(out):: unsaturated_bond_matrix(n_atoms,n_atoms)
    integer, intent(out):: n_bonds

    unsaturated_bond_matrix = 0
    n_bonds = 0
    do i=1, n_atoms
        do j=1, n_atoms
            if (j > i .and. cn_matrix(i,j) > 0 .and. unsaturated_atoms(i) == 1 .and. unsaturated_atoms(j) == 1) then
                n_bonds = n_bonds + 1
                unsaturated_bond_matrix(i,j) = 1
                unsaturated_bond_matrix(j,i) = 1
            endif
        enddo
    enddo

end subroutine get_unsaturated_bond_matrix

subroutine get_unsaturated_bonds(unsaturated_bond_matrix, unsaturated_bonds)
    integer, intent(in) :: unsaturated_bond_matrix(:,:)
    integer, intent(out) :: unsaturated_bonds(:,:)
    integer :: i, j, k, l, counter
    unsaturated_bonds = 0
    k = 1
    do i=1, size(unsaturated_bond_matrix, dim=1)
        do j=1, size(unsaturated_bond_matrix, dim=2)
            if (j > i .and. unsaturated_bond_matrix(i,j) > 0) then
                unsaturated_bonds(1,k) = i 
                unsaturated_bonds(2,k) = j
                k = k + 1
            endif
        enddo
    enddo
end subroutine get_unsaturated_bonds


subroutine check_bo_matrix(cn_matrix, bo_matrix, valence, degree_unsaturation, healthy)
    integer, intent(in) :: cn_matrix(:,:), bo_matrix(:,:)
    integer, intent(in) :: valence(:)
    integer, intent(in) :: degree_unsaturation(:)
    logical, intent(out) :: healthy
    logical :: checked_valence
    integer :: degree, i, j, sum_of_additional_bo

    call check_valence(bo_matrix, valence, checked_valence)

    if (checked_valence .eqv. .false.) then
        healthy = .false.
        return
    endif

    degree  = sum(degree_unsaturation)
    sum_of_additional_bo = 0
    do i=1, size(cn_matrix, dim=1)
        do j=1, size(cn_matrix, dim=2)
            sum_of_additional_bo = sum_of_additional_bo + bo_matrix(i,j) - cn_matrix(i,j)
        enddo
    enddo

    if (sum_of_additional_bo /= degree) then
        healthy = .false.
        return
    endif

    healthy = .true.

end subroutine check_bo_matrix

subroutine check_valence(bo_matrix, valence, healthy)
    integer, intent(in) :: bo_matrix(:,:)
    integer, intent(in) :: valence(:)
    logical, intent(out) :: healthy
    integer :: i
    integer :: actual_valence_per_atom(size(bo_matrix,dim=1))

    do i=1, size(bo_matrix,dim=2)
        actual_valence_per_atom(i) = sum(bo_matrix(:,i))
    enddo

    do i=1, size(bo_matrix,dim=2)
        if (actual_valence_per_atom(i) > valence(i)) then
            healthy = .false.
            return
        endif
    enddo

    healthy = .true.

end subroutine check_valence

subroutine fak(n, f)
    integer, intent(in) :: n
    integer, intent(out):: f
    integer :: i
    f = 1
    do i=1, n
        f = f * i
    enddo
end subroutine fak

end module bond_order_detection

