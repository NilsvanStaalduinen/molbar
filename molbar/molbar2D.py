from molbar.molgraph import Molgraph

if __name__ == "__main__":

    molgraph = Molgraph()

    molgraph.from_file("path/to/2D_file.mol")

    molgraph.define_edges_from_2D()

