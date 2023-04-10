from molbar.helper.parser import MolParser
from molbar.calculation import MolBar

def main() -> None:

    arguments = MolParser().return_arguments()

    MB = MolBar()

    if arguments["remove"]:

        MB._clean_up(files=arguments["files"])

    else:

        MB.calculate(files=arguments["files"],  debug=arguments["debug"], threads=arguments["threads"],
            save=arguments["save"],  timing=arguments["time"],  constraints=arguments["constraints"], progress=arguments["progress"], mode=arguments["mode"], _commandline=True)
    
if __name__ == '__main__':

    main()
