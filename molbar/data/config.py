import json
import os
import logging
import numpy as np
from typing import Any, Dict, List
from molbar.topology.wbo_model import DMPNNClassifierNumpy
from molbar.topography.steric_model import StericModel

class Config:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        try:
            self.config_data = self._load_json_config()
            self.electronic_model = self._load_electronic_model()
            self.steric_model = self._load_steric_model()
        except FileNotFoundError as fnf_error:
            logging.error(f"Configuration file not found: {fnf_error}")
            raise
        except KeyError as key_error:
            logging.error(f"Missing required configuration key: {key_error}")
            raise
        except Exception as e:
            logging.error(f"Failed to load configuration: {e}")
            raise

    def _load_json_config(self) -> Dict[str, Any]:
        config_path = os.path.join(os.path.dirname(__file__), 'config.json')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as file:
            config_data = json.load(file)

        return config_data

    def _load_electronic_model(self):
        model = DMPNNClassifierNumpy(self.config_data)
        return model
    
    def _load_steric_model(self):
        model = StericModel(self.config_data)
        return model

    def get(self, key: str) -> Any:
        return self.config_data.get(key)
    
    def get_element_symbols(self) -> List[str]:
        """
        Get ordered list of element symbols from the periodic table.
        
        Returns element symbols from H (1) to Og (118) in atomic number order.
        Derived from the atomic_numbers mapping in the configuration.
        
        Returns:
            List[str]: Element symbols ordered by atomic number.
            
        Example:
            >>> config = Config()
            >>> symbols = config.get_element_symbols()
            >>> print(symbols[:5])  # ['H', 'He', 'Li', 'Be', 'B']
        """
        atomic_numbers = self.config_data["atomic_numbers"]["values"]
        
        # Create reverse mapping: atomic_number -> symbol
        number_to_symbol = {num: symbol for symbol, num in atomic_numbers.items()}
        
        # Generate ordered list from 1 to 118 (max atomic number)
        max_atomic_number = max(atomic_numbers.values())
        element_symbols = []
        
        for atomic_num in range(1, max_atomic_number + 1):
            if atomic_num in number_to_symbol:
                element_symbols.append(number_to_symbol[atomic_num])
            else:
                # For missing elements, use placeholder (should not happen with complete periodic table)
                element_symbols.append(f"X{atomic_num}")
        
        return element_symbols

config = Config()
