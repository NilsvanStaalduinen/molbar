module unsaturated_graph
implicit none
public :: get_combinations, get_matching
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

end module unsaturated_graph