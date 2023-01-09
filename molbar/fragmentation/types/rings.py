
class RingFragment:

    def __init__(self, ring) -> None:

        self.ring = ring

        self.fragment_indices.append(ring)

        self.add_ring_constraint()
        
    
    def add_ring_constraint(self):

        for i in range(len(self.ring)):

            ring_atom = self.ring[i]

            constrained_dihedral = [self.ring[i-3],self.ring[i-2],self.ring[i-1],ring_atom, 0.0]

            if ring_atom in self.constrained_dihedrals.keys():

                existing_dihedrals = self.constrained_dihedrals[ring_atom]

                existing_dihedrals.append(constrained_dihedral)

                self.constrained_dihedrals[ring_atom] = existing_dihedrals

            else:

                self.constrained_dihedrals[ring_atom] = [constrained_dihedral]