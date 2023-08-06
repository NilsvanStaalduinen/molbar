from molbar.helper.parser import MolParser
from molbar.barcode import get_molbar
from molbar.helper.remove_duplicates import _clean_up

def main() -> None:
    """
    Main function for molbar. Parses arguments and calls the appropriate functions.
    """

    # Parse arguments from commandline
    arguments = MolParser().return_arguments()
    
    # If remove is True, call _clean_up. Creates molbar.csv (one .csv containing all MolBars), unique.csv (duplicate free .csv) and duplicates.csv (containing duplicates). 
    if arguments["remove"]:

        _clean_up(files=arguments["files"])

    else:
        
        # Calls get_molbar.
        get_molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
            save=arguments["save"],  timing=arguments["time"],  input_constraints=arguments["constraints"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)
    
if __name__ == '__main__':

    main()
