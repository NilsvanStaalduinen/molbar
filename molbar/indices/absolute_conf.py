import numpy as np
import molbar.indices.opd as opd


class AbsoluteConfIndex:

    def get_absconf_index(self) -> int:
        """
        Determines absolute configuration index based on "M. Osipov, B. Pickup, D. Dunmur, Mol. Phys. 1995, 84, 1193–1206."

        Returns:
            int: chirality index
        
        # If tetrahedral structure, just calculate the triple product of the three highest prioritized adjacent atoms
        if self.n_atoms == 5 and self.n_core == 1:

            return self.get_bannwarth_4()

        # If trigonal pyramidal structure, just calculate the triple product of the adjacent atoms
        elif self.n_atoms == 4 and self.n_core == 1:

            return self.get_bannwarth_3()

        else:
        """
        # If not tetrahedral or trigonal pyramidal, use the ODP index

        return self.get_odp()

    def get_odp(self) -> int:
        """
        Gets absolute configuration index based on the ODP index  "M. Osipov, B. Pickup, D. Dunmur, Mol. Phys. 1995, 84, 1193–1206."

        Returns:
            int: ODP index
        """

        # Transpose the final idealized geometry array to be in Fortran order
        fgeometry = np.asfortranarray(self.optimized_geometry).transpose()

        # Convert the priorities array to Fortran order
        fpriorities = np.asfortranarray(self.priorities)

        # Get the ODP index from fortran extension
        G_os = opd.opd.get_index(self.n_atoms, fgeometry, fpriorities)

        # Return the ODP index as an integer (1 or -1), thresholding at 0.01
        if G_os > 0.01:

            return 1

        elif G_os < -0.01:

            return -1

        else:

            return 0

    def get_bannwarth_4(self):
        """
        Determines the chirality index for a tetrahedral structure based on the triple product of the three highest prioritized adjacent atoms.

        Returns:
            int: chirality index
        """

        core_index = self.core_indices[0]

        # Define the geometry array as the difference between the idealized geometry and the core atom
        geometry = np.array([self.optimized_geometry[i] - self.optimized_geometry[core_index]
                            for i in range(self.n_atoms) if i != core_index])

        # Define the priorities array as the priorities of the adjacent atoms
        prio = np.array([self.priorities[i]
                        for i in range(self.n_atoms) if i != core_index])

        # If there are four unique priorities, calculate the determinant of the geometry array
        if len(set(prio)) == 4:
            # Get the indices of the three highest priorities
            idx = prio.argsort()[-3:]
            # Calculate the determinant of the geometry array
            det = np.linalg.det(
                np.array([geometry[idx[0]], geometry[idx[1]], geometry[idx[2]]]))

            if det > 0.1:

                return 1

            elif det < 0.1:

                return -1

            else:

                return 0

        else:

            return 0

    def get_bannwarth_3(self):
        """
        Determines the chirality index for a trigonal pyramidal structure based on the triple product of the three highest prioritized adjacent atoms.

        Returns:
            int: chirality index
        """
        core_index = self.core_indices[0]

        # Define the geometry array as the difference between the idealized geometry and the core atom
        geometry = np.array([self.optimized_geometry[i] - self.optimized_geometry[core_index]
                            for i in range(self.n_atoms) if i != core_index])

        # Define the priorities array as the priorities of the adjacent atoms
        prio = np.array([self.priorities[i]
                        for i in range(self.n_atoms) if i != core_index])
        # If there are three unique priorities, calculate the determinant of the geometry array
        if len(set(prio)) == 3:
            # Get the indices of the three highest priorities
            idx = prio.argsort()[-3:]
            # Calculate the determinant of the geometry array
            det = np.linalg.det(
                np.array([geometry[idx[0]], geometry[idx[1]], geometry[idx[2]]]))

            if det > 0.5:

                return 1

            elif det < -0.5:

                return -1

            else:

                return 0

        else:

            return 0
