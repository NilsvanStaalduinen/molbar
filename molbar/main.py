from molbar.helper.parser import MolParser
from molbar.barcode import get_molbar
from molbar.remove import clean_up

def main() -> None:

    arguments = MolParser().return_arguments()

    if arguments["remove"]:

        clean_up(files=arguments["files"])

    else:

        get_molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
            save=arguments["save"],  timing=arguments["time"],  constraints=arguments["constraints"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)
    
if __name__ == '__main__':

    main()
