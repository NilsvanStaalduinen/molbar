from molbar.helper.parser import MolParser
from molbar.molbar import get_molbar

def main() -> None:

    arguments = MolParser().return_arguments()

    if arguments["remove"]:

        pass

    else:

        get_molbar(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
            save=arguments["save"],  timing=arguments["time"],  constraints=arguments["constraints"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)
    
if __name__ == '__main__':

    main(["/Users/nilsvanstaalduinen/molbar/example/tetrakis_dimethylamino_allene.xyz"])
