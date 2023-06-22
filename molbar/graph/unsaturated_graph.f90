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
    integer :: matching(2,k), matching2(2,k)

    do i=1, n_bonds
        call get_matching(n_atoms, i, bonds, k, matching)
        combinations(:,:,i) = matching
    enddo

end subroutine get_combinations


subroutine get_matching(n_atoms, starting_edge_id, bonds, k, matching)

    integer, intent(in) :: n_atoms
    integer, intent(in) :: starting_edge_id
    integer, intent(in) :: bonds(:,:)
    integer, intent(in) :: k
    integer, intent(out) :: matching(:, :)
    
    integer :: queue(n_atoms), visited(n_atoms), all_degrees(n_atoms), current_edge(2)
    integer :: i, next_node, match_edge_id
    logical :: node_success, edge_success

    queue = 0

    visited = 0

    matching = 0

    current_edge = bonds(:, starting_edge_id)

    matching(:, 1) = current_edge

    match_edge_id = 2

    if (k == 1) then
        return
    end if

    do i=1, n_atoms

        visited(current_edge(1)) = 1
        visited(current_edge(2)) = 1
        queue(current_edge(1)) = 0
        queue(current_edge(2)) = 0

        call get_degree(bonds, visited, all_degrees)

        call queue_atoms(n_atoms, current_edge, all_degrees, visited, bonds, queue)

        call get_next_node(queue, visited, all_degrees, next_node, node_success)

        if (node_success .eqv. .False.) then
            return
        end if

        call get_next_edge(next_node, bonds, visited, all_degrees, current_edge, edge_success)

        if (edge_success .eqv. .False.) then
            
            visited(next_node) = 1

            queue(next_node) = 0

        else if (edge_success .eqv. .True.) then

            matching(:, match_edge_id) = current_edge

            match_edge_id = match_edge_id + 1

        end if

        if (match_edge_id > k) then
            return
        end if

    enddo 

end subroutine get_matching


subroutine get_next_edge(next_node, bonds, visited, all_degrees, next_edge, success)

    integer, intent(in) :: next_node
    integer, intent(in) :: bonds(:,:)
    integer, intent(in) :: visited(:)
    integer, intent(in) :: all_degrees(:)
    integer, intent(inout) :: next_edge(:)
    logical, intent(inout) :: success

    integer :: n_trial_atoms, i, j
    integer, allocatable :: trial_atoms(:)

    success = .False.

    n_trial_atoms = 0

    do i=1, size(bonds, dim=2)
        if (next_node == bonds(1,i) .and. visited(bonds(2,i)) == 0) then
            n_trial_atoms = n_trial_atoms + 1
        else if (next_node == bonds(2,i) .and. visited(bonds(1,i)) == 0) then
            n_trial_atoms = n_trial_atoms + 1
        end if
    end do

    allocate(trial_atoms(n_trial_atoms))
     if (n_trial_atoms == 0) then
        return
    end if

    trial_atoms = 0

    j = 1

    do i=1, size(bonds, dim=2)
        if (next_node == bonds(1,i) .and. visited(bonds(2,i)) == 0) then

            trial_atoms(j) = bonds(2,i)

            j = j + 1

        else if (next_node == bonds(2,i) .and. visited(bonds(1,i)) == 0) then

            trial_atoms(j) = bonds(1,i)

            j = j + 1

        end if

    end do

    if (n_trial_atoms == 1) then
        success = .True.
        next_edge(1) = next_node
        next_edge(2) = trial_atoms(1)
    end if

    if (n_trial_atoms > 1) then

        success = .True.

        next_edge(1) = next_node

        next_edge(2) = trial_atoms(1)

        do i=2, n_trial_atoms

            if (all_degrees(trial_atoms(i)) < all_degrees(next_edge(2))) then

                next_edge(2) = trial_atoms(i)

            end if

        end do

    end if

    deallocate(trial_atoms)
    
end subroutine get_next_edge

subroutine get_next_node(queue, visited, all_degrees, next_node, success)

    integer, intent(in) :: queue(:)
    integer, intent(in) :: visited(:)
    integer, intent(in) :: all_degrees(:)
    integer, intent(inout) :: next_node
    logical, intent(inout) :: success

    integer :: i, j, priority, current_degree

    next_node = 0

    priority = 0

    success = .False.

    do i=1, size(queue)
        if (queue(i) > priority .and. visited(i) == 0) then
            next_node = i
            priority = queue(i)
            success = .True.
        end if
    end do

    current_degree = 99999999

    if (next_node > 0) then
        return
    else if (next_node == 0) then
        current_degree = 0
        do i=1, size(queue)
            if (visited(i) == 0) then
                if (all_degrees(i) < current_degree) then
                    current_degree = all_degrees(i)
                    next_node = i
                    success = .True.
                end if
            end if
        end do
    end if

end subroutine get_next_node

subroutine get_degree(bonds, visited, all_degrees)
    integer, intent(in) :: visited(:)
    integer, intent(in) :: bonds(:,:)
    integer, intent(inout) :: all_degrees(:)
    integer :: i, atoma, atomb

    all_degrees = 1

    do i=1, size(bonds, dim=2)

        atoma = bonds(1,i)
        atomb = bonds(2,i)

        if (visited(bonds(2,i)) == 0) then
            all_degrees(atoma) = all_degrees(atoma) + 1
        end if

        if (visited(bonds(1,i)) == 0) then
            all_degrees(atomb) = all_degrees(atomb) + 1
        end if         
        
    end do

end subroutine get_degree

subroutine queue_atoms(n_atoms, edge, all_degrees, visited, bonds, queue)

    integer, intent(in) :: n_atoms
    integer, intent(in) :: edge(:)
    integer, intent(in) :: all_degrees(:)
    integer, intent(in) :: visited(:)
    integer, intent(in) :: bonds(:,:)
    integer, intent(inout) :: queue(:)

    integer :: adjacent_atoms(n_atoms), atom_a, atom_b, trial_atom, n_adjacent_atoms, priority
    integer, allocatable :: degrees(:), sorted_degree_indices(:), next_atoms(:)
    logical :: trial_atom_in_queue 
    integer :: i, j

    adjacent_atoms = 0

    atom_a = edge(1)
    atom_b = edge(2)

    
    do i=1 , size(bonds, dim=2)

        trial_atom = 0

        trial_atom_in_queue = .True.

        if (atom_a == bonds(1,i) .or. atom_b == bonds(1,i)) then

            trial_atom = bonds(2,i)

        end if

        if (atom_a == bonds(2,i) .or. atom_b == bonds(2,i)) then

            trial_atom = bonds(1,i)

        end if

        if (trial_atom > 0) then

            call check_atom_in_queue(trial_atom, queue, trial_atom_in_queue)

            if ((trial_atom_in_queue .eqv. .false.) .and. (visited(trial_atom) == 0)) then

                adjacent_atoms(trial_atom) = 1
            
            end if
        end if
    end do

    n_adjacent_atoms = sum(adjacent_atoms)

    allocate(next_atoms(n_adjacent_atoms))

    j = 1
    do i=1, n_atoms
        if (adjacent_atoms(i) == 1) then
            next_atoms(j) = i
            j = j + 1
        end if
    end do

    allocate(degrees(n_adjacent_atoms))

    allocate(sorted_degree_indices(n_adjacent_atoms))

    degrees = 0

    j = 1

    do i=1, n_atoms
        if (adjacent_atoms(i) == 1) then
            degrees(j) = all_degrees(i)
            j = j + 1
        end if
    end do

    priority = 1

    !call sort_index(degrees, sorted_degree_indices)

    do i=1, n_adjacent_atoms
        queue(next_atoms(i)) = priority
        priority = priority + 1
    end do

    do i=1, n_atoms
        if (queue(i) > 0) then
            queue(i) = queue(i) + priority
        end if
    end do

    deallocate(next_atoms)
    deallocate(degrees)
    deallocate(sorted_degree_indices)

end subroutine queue_atoms

subroutine check_atom_in_queue(atom, queue, atom_in_queue)
    integer, intent(in) :: atom
    integer, dimension(:) :: queue
    logical, intent(out) :: atom_in_queue

    if (queue(atom) > 0) then
        atom_in_queue = .true.
    else
        atom_in_queue = .false.
    end if

end subroutine check_atom_in_queue

end module unsaturated_graph