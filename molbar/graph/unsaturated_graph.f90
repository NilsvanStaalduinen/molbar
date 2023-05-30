module unsaturated_graph
implicit none
public :: get_combinations, get_matching, get_starting_edge
integer, parameter :: wp = selected_real_kind(15)
contains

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

subroutine get_starting_edge(edges, start_id)
    integer, intent(in) :: edges(:,:)
    integer, intent(out) :: start_id
    integer :: frequency(maxval(edges))
    integer :: i, j, minimal_frequency, start_atom

    frequency = 0

    start_id = 1

    !write(*,*) size(edges, dim=2), start_id

    do i=1, size(edges, dim=2)
        frequency(edges(1,i)) = frequency(edges(1,i)) + 1
        frequency(edges(2,i)) = frequency(edges(2,i)) + 1
    end do

    minimal_frequency = minval(frequency)
    do j=1, size(frequency)
        if (frequency(j) == minimal_frequency) then
            start_atom = j
        end if
    end do

    do i=1, size(edges, dim=2)
        if (edges(1,i) == start_atom .or. edges(2,i) == start_atom) then
            start_id = i
            return
        end if
    end do

end subroutine get_starting_edge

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

subroutine get_next_edge(start, bonds, visited, next_bond, found)
    integer, dimension(2), intent(in) :: start
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(in) :: visited
    integer, dimension(2), intent(out) :: next_bond
    integer, dimension(2) :: trial_bond
    logical, intent(out) :: found
    integer :: degrees(size(visited))
    integer :: next_atom, next_next_atom, final_next_atom, final_next_next_atom, lowest_degree
    logical :: next_atom_found,next_next_atom_found,final_next_atom_found, final_next_next_atom_found
    integer :: i, j
    
    final_next_atom_found = .false.
    found = .false.
    final_next_atom = 0
    final_next_next_atom_found = 0
    lowest_degree = 9999
    call get_degree_for_atoms(bonds, visited, degrees)

    do i = 1, size(bonds, dim=2)
        trial_bond = bonds(:,i)
        next_atom = 0
        next_atom_found = .false.
        if (start(1) == trial_bond(1) .and. start(2) /= trial_bond(2) .and. visited(trial_bond(2)) == 0) then
            next_atom = trial_bond(2)
            next_atom_found = .true.
        else if (start(1) == trial_bond(2) .and. start(2) /= trial_bond(1) .and. visited(trial_bond(1)) == 0) then
            next_atom = trial_bond(1)
            next_atom_found = .true.
        else if (start(2) == trial_bond(1) .and. start(1) /= trial_bond(2) .and. visited(trial_bond(2)) == 0) then
            next_atom = trial_bond(2)
            next_atom_found = .true.
        else if (start(2) == trial_bond(2) .and. start(1) /= trial_bond(1) .and. visited(trial_bond(1)) == 0) then
            next_atom = trial_bond(1)
            next_atom_found = .true.
        endif
        if (next_atom_found) then
            if (degrees(next_atom) < lowest_degree) then
                lowest_degree = degrees(next_atom)
                final_next_atom = next_atom
                final_next_atom_found = .true. 
            end if
        end if
    end do
    lowest_degree = 9999
    if (final_next_atom_found) then
        final_next_next_atom_found = .false.
        do i = 1, size(bonds, dim=2)
            next_next_atom_found = .false.
            trial_bond = bonds(:,i)
            if (final_next_atom  == trial_bond(1) .and. visited(trial_bond(2)) == 0) then
                next_next_atom = trial_bond(2)
                next_next_atom_found = .true.
            else if (final_next_atom == trial_bond(2) .and. visited(trial_bond(1)) == 0) then
                next_next_atom = trial_bond(1)
                next_next_atom_found = .true.
            end if

            if (next_next_atom_found) then
                if (degrees(next_next_atom) < lowest_degree) then
                    lowest_degree = degrees(next_next_atom)
                    final_next_next_atom = next_next_atom
                    final_next_next_atom_found = .true. 
                end if
            end if
        enddo
    endif
    if (final_next_next_atom_found) then
        next_bond(1) = final_next_atom
        next_bond(2) = final_next_next_atom
        found = .true.
    end if
end subroutine get_next_edge

subroutine get_degree_for_atoms(bonds, visited, degrees)
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(out) :: degrees
    integer, dimension(:), intent(in) :: visited
    integer :: i
    degrees = 0
    do i=1, size(degrees)
        call get_degree_for_atom(i, bonds, visited, degrees(i))
    end do
end subroutine get_degree_for_atoms

subroutine get_degree_for_atom(atom, bonds, visited, degree)
    integer, intent(in) :: atom
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(in) :: visited
    integer, intent(out) :: degree
    integer :: i

    degree = 0

    do i=1, size(bonds, dim=2)
        if (atom == bonds(1,i) .and. visited(bonds(2,i)) == 0) then
            degree = degree + 1
        else if (atom == bonds(2,i) .and. visited(bonds(1,i)) == 0) then
            degree = degree + 1
        end if
    end do
end subroutine get_degree_for_atom

subroutine get_random_edge(bonds, visited, random_bond, found)
    integer, dimension(:, :), intent(in) :: bonds
    integer, dimension(:), intent(in) :: visited
    integer :: degrees(size(visited))
    integer, dimension(2), intent(out) :: random_bond
    logical, intent(out) :: found
    integer :: i, j,lowest_degree, next_atom,next_next_atom

    found = .false.
    random_bond = 0
    next_atom = 0
    next_next_atom = 0
    call get_degree_for_atoms(bonds, visited, degrees)
    lowest_degree = 9999

    do i=1, size(visited)
        if (visited(i) == 0 .and. degrees(i) /= 0) then
            if (degrees(i) < lowest_degree) then
                lowest_degree = degrees(i)
                next_atom = i
            endif
        endif
    enddo

    if (next_atom == 0) then
        return
    endif

    lowest_degree = 9999

    do j=1, size(bonds, dim=2)
        if (bonds(1,j) == next_atom .and. visited(bonds(2,j)) == 0) then
            next_next_atom = bonds(2,j)
            if (degrees(next_next_atom) < lowest_degree) then
                random_bond(1) = next_atom
                random_bond(2) = next_next_atom
                found = .true.
            endif
        else if (bonds(2,j) == next_atom .and. visited(bonds(1,j)) == 0) then
            next_next_atom = bonds(1,j)
            if (degrees(next_next_atom) < lowest_degree) then
                random_bond(1) = next_atom
                random_bond(2) = next_next_atom
                found = .true.
            endif
        endif
    enddo

end subroutine get_random_edge

end module unsaturated_graph