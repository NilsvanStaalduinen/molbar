from molbar.molecule import Molecule
from molbar.barcodes.topology import Topology
from molbar.barcodes.topography import Topography

class Spectra:

    def __init__(self, file="coord.xyz", debug=False):

        self.file = file

        self.debug = debug

        self.Mol = Molecule(file)

        self.topology_spectrum, self.tautomer_spectrum = self.get_topology_spectrum()

        self.enantiomeric_spectrum, self.diastereomeric_spectrum = self.get_topography_spectrum()

    def get_topology_spectrum(self):

        Topol = Topology(self.Mol)

        return Topol.spectrum, Topol.tautomer_spectrum

    def get_topography_spectrum(self):

        Topog = Topography(self.Mol)

        return Topog.diastereomeric_spectrum, Topog.enantiomeric_spectrum

    def return_spectra(self):

        return self.topology_spectrum, self.tautomer_spectrum, self.enantiomeric_spectrum, self.diastereomeric_spectrum

        
