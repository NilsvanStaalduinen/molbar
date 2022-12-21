from molbar.molecule import Molecule
from molbar.barcodes.topology import Topology

class Spectra:

    def __init__(self, file_path):

        self.file_path = file_path

        self.Mol = Molecule(file_path)

        self.topology_spectrum, self.tautomer_spectrum = self.get_topography_spectrum()

        self.enantiomeric_spectrum = [8, 9, 10, 11]

        self.diastereomeric_spectrum = [12, 13, 14, 15]

    def get_topography_spectrum(self):

        Topo = Topology(self.Mol)

        return Topo.spectrum, Topo.tautomer_spectrum

         
    def return_spectra(self):

        return self.topology_spectrum, self.tautomer_spectrum, self.enantiomeric_spectrum, self.diastereomeric_spectrum

        
