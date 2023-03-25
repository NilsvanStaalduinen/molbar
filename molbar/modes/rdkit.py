
class RDKit:

    def __init__(self) -> None:
        
        mol = Chem.MolFromXYZFile(self.file)

        Chem.rdDetermineBonds.DetermineBonds(mol, charge=0)

        mol = Chem.RemoveAllHs(mol)

        self.smiles = Chem.MolToSmiles(mol, canonical=True)

        self.inchi = Chem.MolToInchi(mol)
    
