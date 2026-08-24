from molbar.utils.symcheck import determine_potential_chirality
from molbar.utils.optimizer import optimize_geometry

def main():
    # Args: file that can be read via ase
    import sys
    from ase.io import read
    if len(sys.argv) != 2:
        print("Usage: python symcheck.py <molecule_file>")
        sys.exit(1)
    #First idealize the molecule using molopt

    molecule = read(sys.argv[1])
    atomic_numbers = molecule.get_atomic_numbers()
    converged, final_energy, final_geometry, n_steps, duration, message = optimize_geometry(
        file=sys.argv[1],
        verbose=False
    )
    can_be_chiral, schoenflies = determine_potential_chirality(final_geometry, priorities=atomic_numbers)
    print(f"Can be chiral: {can_be_chiral}, Point group: {schoenflies}")

if __name__ == "__main__":
    main()
