import numpy as np

class Coordination:

    def __init__(self) -> None:

        pass
    
    def define_rij0(self, include_all=False):

        rcov = self.return_node_data(attribute="rcov", include_all=include_all)

        n_atoms = self.return_n_atoms(include_all=include_all)

        rij0 = np.zeros((n_atoms, n_atoms))

        for i, ith_rcov in enumerate(rcov):

            for j, jth_rcov in enumerate(rcov):

                if j > i:

                    rij0[i,j] += ith_rcov + jth_rcov

                    rij0[j,i] += ith_rcov + jth_rcov

        return rij0
    
    def return_d3(self, rij_ratio):

        k1 = 16

        k2 = 4./3.

        d3_matrix = 1/(1+np.exp(-k1*(k2*rij_ratio-1)))

        np.fill_diagonal(d3_matrix, 0)

        cn_d3 = np.sum(d3_matrix, axis=1)

        return cn_d3


    def get_edges(self, include_all=False):

        n_atoms = self.return_n_atoms(include_all=include_all)
        
        rij = self.return_distance_matrix(include_all=include_all)

        np.fill_diagonal(rij, 1.0)

        rij0 = self.define_rij0(include_all=include_all)

        r0 = rij0.copy()

        rij_ratio = rij0/rij

        cn_d3 = self.return_d3(rij_ratio)

        cn_fak = self.return_node_data(attribute="cn_fak", include_all=include_all)

        per_fak = self.return_node_data(attribute="per_fak", include_all=include_all)

        en = self.return_node_data(attribute="en_pauling", include_all=include_all)

        for i in range(n_atoms):

            for j in range(n_atoms):

                if j > i:

                    r_sft = (cn_fak[i]*cn_d3[i] + cn_fak[j]*cn_d3[j])*0.529177

                    delta_en = np.abs(en[i] - en[j])

                    k1 = 5e-3*(per_fak[i,0] + per_fak[j,0])

                    k2 = 5e-3*(per_fak[i,1] + per_fak[j,1])

                    factor = (1-k1*delta_en - k2*delta_en**2)

                    rij0[i,j] += r_sft

                    rij0[j,i] += r_sft
                    
                    rij0[i,j] *= factor

                    rij0[j,i] *= factor

        indices = np.where(rij < rij0)

        return [row for row in np.column_stack(indices) if row[1] > row[0]], r0

#if __name__ == "__main__":
    
#    molgraph = MolGraph(filepath="example/l_alanine.xyz")

#    molgraph.read_file()

#    Coordination(molgraph)

#    print(molgraph.return_node_data(attribute="coordinates"))






   