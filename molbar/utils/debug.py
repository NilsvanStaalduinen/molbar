"""
MolBar - Molecular Barcode Package
Copyright (c) 2025 Nils van Staalduinen, Christoph Bannwarth
SPDX-License-Identifier: MIT

This software is part of the MolBar package for molecular structure analysis
and barcode generation. It provides functionality for computing molecular
barcodes from atomic coordinates and structure files.
"""

import json
import os
import shutil
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
from molbar.utils.printer import Printer


class MolBarDebugger:
    """
    Comprehensive debugging utility for MolBar molecular analysis.
    
    This class provides functionality for creating debug directories, serializing
    molecular data, and generating detailed analysis reports for debugging purposes.
    
    Attributes:
        base_path (str): Base directory for debug output
        logger (logging.Logger): Logger for debug operations
        indent_level (int): JSON indentation level for output formatting
    """
    
    def __init__(self, base_path: Optional[str] = None, indent_level: int = 4):
        """
        Initialize the MolBarDebugger.
        
        Args:
            base_path (str, optional): Base directory for debug output. 
                                     If None, uses current directory.
            indent_level (int): JSON indentation level for pretty printing.
        """
        self.base_path = base_path or os.getcwd()
        self.indent_level = indent_level
        self.logger = self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """Set up logger for debug operations."""
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
        
    def create_debug_directory(self, debug_path: str, force_recreate: bool = True) -> bool:
        """
        Create directory for debug files with proper error handling.
        
        Args:
            debug_path (str): Debug directory path to create.
            force_recreate (bool): Whether to remove existing directory first.
            
        Returns:
            bool: True if directory was created successfully, False otherwise.
            
        Raises:
            OSError: If directory creation fails.
        """
        try:
            debug_path = Path(debug_path)
            
            if debug_path.exists() and force_recreate:
                if debug_path.is_dir():
                    shutil.rmtree(debug_path, ignore_errors=True)
                    self.logger.debug(f"Removed existing debug directory: {debug_path}")
                else:
                    debug_path.unlink()
                    self.logger.debug(f"Removed existing debug file: {debug_path}")
                    
            debug_path.mkdir(parents=True, exist_ok=True)
            self.logger.debug(f"Created debug directory: {debug_path}")
            return True
            
        except (OSError, PermissionError) as e:
            self.logger.error(f"Failed to create debug directory {debug_path}: {e}")
            raise OSError(f"Could not create debug directory: {e}")
            
    def get_debug_path(self, filepath: str) -> Optional[str]:
        """
        Generate debug directory path from input file path.
        
        Args:
            filepath (str): Path to the input molecular structure file.
            
        Returns:
            str or None: Debug directory path, or None if filepath is invalid.
        """
        if not filepath or not isinstance(filepath, str):
            self.logger.warning("Invalid filepath provided for debug path generation")
            return None
            
        try:
            filepath = Path(filepath)
            if not filepath.name:
                return None
                
            parent_dir = filepath.parent
            stem = filepath.stem
            suffix = filepath.suffix.replace(".", "") if filepath.suffix else "unknown"
            
            debug_dir_name = f"data_molbar_{stem}_{suffix}"
            debug_path = parent_dir / debug_dir_name
            
            return str(debug_path)
            
        except Exception as e:
            self.logger.error(f"Error generating debug path for {filepath}: {e}")
            return None
            
    def write_debug_data(self, data: Dict[str, Any], debug_path: str, 
                        filename: str = "output.json") -> bool:
        """
        Write debug data to JSON file with proper error handling.
        
        Args:
            data (dict): Debug data dictionary to serialize.
            debug_path (str): Directory path for debug output.
            filename (str): Name of the output JSON file.
            
        Returns:
            bool: True if data was written successfully, False otherwise.
            
        Raises:
            ValueError: If data is not serializable.
            OSError: If file writing fails.
        """
        if not isinstance(data, dict):
            raise ValueError("Debug data must be a dictionary")
            
        try:
            debug_path = Path(debug_path)
            output_file = debug_path / filename
            
            # Ensure debug directory exists
            debug_path.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=self.indent_level, ensure_ascii=False)
                
            self.logger.debug(f"Debug data written to: {output_file}")
            return True
            
        except (TypeError, ValueError) as e:
            self.logger.error(f"Data serialization error: {e}")
            raise ValueError(f"Failed to serialize debug data: {e}")
        except (OSError, PermissionError) as e:
            self.logger.error(f"File writing error: {e}")
            raise OSError(f"Failed to write debug file: {e}")
            
    def prepare_molecular_debug_data(self, molbar: Any, mol: Any) -> Dict[str, Any]:
        """
        Prepare comprehensive debug data from molecular analysis results.
        
        Args:
            molbar: MolBar calculation results.
            mol: Molecular object with analysis data.
            
        Returns:
            dict: Comprehensive debug data dictionary.
        """
        if mol is None:
            raise ValueError("Molecular object cannot be None")
            
        try:
            data = {
                "MolBar": self._serialize_molbar_data(molbar),
                "molecular_properties": self._extract_molecular_properties(mol),
                "geometric_analysis": self._extract_geometric_analysis(mol),
                "topological_analysis": self._extract_topological_analysis(mol),
                "spectral_data": self._extract_spectral_data(mol),
                "fragment_analysis": self._extract_fragment_analysis(mol),
                "metadata": self._generate_metadata(mol)
            }
            self.logger.debug("Molecular debug data prepared successfully")
            return data
            
        except Exception as e:
            self.logger.error(f"Error preparing molecular debug data: {e}")
            raise
            
    def _serialize_molbar_data(self, molbar: Any) -> Any:
        """Convert MolBar data to serializable format."""
        if molbar is None:
            return None
        if isinstance(molbar, np.ndarray):
            return molbar.tolist()
        if hasattr(molbar, 'tolist'):
            return molbar.tolist()
        return molbar
        
    def _safe_get_attribute(self, obj: Any, attr: str, default: Any = None) -> Any:
        """Safely get attribute from object with default fallback."""
        try:
            if hasattr(obj, attr):
                value = getattr(obj, attr)
                if isinstance(value, np.ndarray):
                    return value.tolist()
                return value
            return default
        except Exception:
            return default
            
    def _extract_molecular_properties(self, mol: Any) -> Dict[str, Any]:
        """Extract basic molecular properties."""
        return {
            "elements": {
                i + 1: elem for i, elem in enumerate(
                    self._safe_get_attribute(mol, "elements", [])
                )
            },
            "atomic_numbers": {
                i + 1: int(Z) for i, Z in enumerate(
                    self._safe_get_attribute(mol, "atomic_numbers", [])
                )
            },
            "coordination_numbers": {
                i + 1: int(cn) for i, cn in enumerate(
                    self._safe_get_attribute(mol, "cn", [])
                )
            },
            "priorities": {
                i + 1: int(round(prio)) for i, prio in enumerate(
                    self._safe_get_attribute(mol, "priorities", [])
                )
            } if hasattr(mol, "priorities") else {}
        }
        
    def _extract_geometric_analysis(self, mol: Any) -> Dict[str, Any]:
        """Extract geometric analysis data."""
        return {
            "geometry_classes": {
                i + 1: gc for i, gc in enumerate(
                    self._safe_get_attribute(mol, "geometry_classes", [])
                )
            },
            "geometry_probabilities": {
                i + 1: round(p, 3) for i, p in enumerate(
                    self._safe_get_attribute(mol, "geometry_proba", [])
                )
            }
        }
        
    def _extract_topological_analysis(self, mol: Any) -> Dict[str, Any]:
        """Extract topological analysis data."""
        try:
            bonds = []
            rigid_bonds = []
            high_wbo_bonds = []
            rings = []
            
            # Extract bond information
            cn_matrix = self._safe_get_attribute(mol, "cn_matrix")
            if cn_matrix is not None and len(cn_matrix) > 0:
                bonds = (np.argwhere(np.triu(np.array(cn_matrix))) + 1).tolist()
                
            rigidity_matrix = self._safe_get_attribute(mol, "rigidity_matrix")
            if rigidity_matrix is not None and len(rigidity_matrix) > 0:
                rigid_bonds = (np.argwhere(np.triu(np.array(rigidity_matrix))) + 1).tolist()
                
            high_wbo_bonds = self._safe_get_attribute(mol, "electronic_bonds")
            electronic_bond_probabilities = self._safe_get_attribute(mol, "electronic_bond_probabilities")
            if high_wbo_bonds is not None and len(high_wbo_bonds) > 0:
                high_wbo_bonds = (np.array(high_wbo_bonds) + 1).tolist()

            if high_wbo_bonds is not None and len(high_wbo_bonds) > 0:
                high_wbo_bonds = [
                    (bond, round(proba, 3)) for bond, proba in zip(
                        high_wbo_bonds, electronic_bond_probabilities or []
                    )
                ] if electronic_bond_probabilities is not None else high_wbo_bonds
            
            hindered_bonds = self._safe_get_attribute(mol, "steric_bonds")
            hindered_bonds_proba = self._safe_get_attribute(mol, "steric_bond_probabilities")
            if hindered_bonds is not None and len(hindered_bonds) > 0:
                hindered_bonds = (np.array(hindered_bonds) + 1).tolist()

            hindered_bonds = [
                (bond, round(float(proba), 3)) for bond, proba in zip(
                    hindered_bonds, hindered_bonds_proba or []
                )
            ] if hindered_bonds_proba is not None else hindered_bonds
            
            # Extract ring information
            rings_data = self._safe_get_attribute(mol, "rings", [])
            if rings_data:
                rings = [(np.array(ring) + 1).tolist() for ring in rings_data]
                
            return {
                "bonds": bonds,
                "rigid_bonds": rigid_bonds,
                "electronic_bonds": high_wbo_bonds,
                "steric_bonds": hindered_bonds,
                "rings": rings
            }
        
        except Exception as e:
            self.logger.warning(f"Error extracting topological data: {e}")
            return {"bonds": [], "rigid_bonds": [], "electronic_bonds": [], "steric_bonds": [], "rings": []}

    def _extract_spectral_data(self, mol: Any) -> Dict[str, Any]:
        """Extract spectral analysis data."""
        return {
            "topology_spectrum": self._safe_get_attribute(mol, "topology_spectrum", []),
            "heavy_atom_topology_spectrum": self._safe_get_attribute(
                mol, "heavy_topology_spectrum", []
            ),
            "topography_spectrum": self._safe_get_attribute(mol, "topography_spectrum", []),
            "chirality_spectrum": self._safe_get_attribute(mol, "chirality_spectrum", []),
            "unified_coulomb_matrix": self._safe_get_attribute(mol, "unified_coulomb_matrix", [])
        }
        
    def _extract_fragment_analysis(self, mol: Any) -> Dict[str, Any]:
        """Extract fragment analysis data."""
        try:
            fragments = getattr(mol, "fragments", {})
            if not fragments:
                return {
                    "fragment_count": 0,
                    "final_energies": ["no fragments found"],
                    "fragment_data": {}
                }
                
            fragment_data = {}
            final_energies = []
            
            for frag_id, frag_data in fragments.items():
                try:
                    fragment_info = self._prepare_fragment_data(mol, frag_id)
                    fragment_data[str(frag_id)] = fragment_info
                    
                    if "final_energy" in frag_data:
                        final_energies.append(frag_data["final_energy"])
                        
                except Exception as e:
                    self.logger.warning(f"Error processing fragment {frag_id}: {e}")
                    continue
                    
            return {
                "fragment_count": len(fragments),
                "final_energies": final_energies,
                "fragment_data": fragment_data
            }
            
        except Exception as e:
            self.logger.warning(f"Error extracting fragment analysis: {e}")
            return {
                "fragment_count": 0,
                "final_energies": ["error extracting fragments"],
                "fragment_data": {}
            }
            
    def _prepare_fragment_data(self, mol: Any, frag_id: int) -> Dict[str, Any]:
        """
        Prepare detailed data for a specific molecular fragment.
        
        Args:
            mol: Molecular object containing fragment data.
            frag_id (int): Fragment identifier.
            
        Returns:
            dict: Fragment-specific analysis data.
        """
        try:
            fragments = getattr(mol, "fragments", {})
            if frag_id not in fragments:
                return {}
                
            fragment_data = fragments[frag_id]
            
            def safe_fragment_get(key: str, default: Any = None) -> Any:
                """Helper function for fragment-specific attributes."""
                value = fragment_data.get(key, default)
                if isinstance(value, np.ndarray):
                    return value.tolist()
                return value
                
            # Extract fragment atoms and coordinates
            atoms = safe_fragment_get("atoms", np.array([]))
            coordinates = safe_fragment_get("coordinates", np.array([]))
            core_indices = safe_fragment_get("core_indices", np.array([]))
            
            data = {
                "final_energy": safe_fragment_get("final_energy"),
                "chirality_index": safe_fragment_get("G0"),
                "convergence": str(safe_fragment_get("convergence")),
                "atoms": [int(atom)+1 for atom in atoms],          
                "core_indices": core_indices,
                "coordinates": coordinates if isinstance(coordinates, list) else 
                             coordinates.tolist() if hasattr(coordinates, 'tolist') else [],
                "coulomb_matrix": safe_fragment_get("coulomb_matrix", [])
            }
            
            # Generate XYZ file for fragment if possible
            try:
                self._write_fragment_xyz(mol, frag_id, data)
            except Exception as e:
                self.logger.warning(f"Could not write XYZ file for fragment {frag_id}: {e}")
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error preparing fragment {frag_id} data: {e}")
            return {}
            
    def _write_fragment_xyz(self, mol: Any, frag_id: int, fragment_data: Dict[str, Any]) -> None:
        """Write XYZ file for molecular fragment."""
        try:
            if not hasattr(mol, 'filepath') or not mol.filepath:
                return
                
            debug_path = self.get_debug_path(mol.filepath)
            if not debug_path:
                return
                
            # Ensure debug directory exists
            Path(debug_path).mkdir(parents=True, exist_ok=True)
            
            xyz_filepath = os.path.join(debug_path, f"{frag_id + 1}.xyz")
            
            atoms = fragment_data.get("atoms", [])
            coordinates = fragment_data.get("coordinates", [])
            
            if not atoms or not coordinates:
                return
                
            # Get elements for fragment atoms (convert back to 0-indexed)
            elements = getattr(mol, "elements", [])
            if len(elements) >= max(atoms):
                fragment_elements = [elements[atom - 1] for atom in atoms]
                
                # Create Printer instance and write XYZ file
                printer = Printer(
                    n_atoms=len(coordinates),
                    energy="",
                    coordinates=coordinates,
                    elements=fragment_elements,
                    path=xyz_filepath
                )
                printer.print()
                
                self.logger.debug(f"Fragment {frag_id + 1} XYZ file written to: {xyz_filepath}")
                
        except Exception as e:
            self.logger.warning(f"Error writing fragment {frag_id} XYZ file: {e}")
            
    def _generate_metadata(self, mol: Any) -> Dict[str, Any]:
        """Generate metadata for debug output."""
        import datetime
        timings = getattr(mol, 'timings', {})
        
        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "source_file": getattr(mol, 'filepath', 'unknown'),
            "num_atoms": len(getattr(mol, 'elements', [])),
            "calculation_timings": timings
        }
        
    def write_comprehensive_debug(self, molbar: Any, mol: Any, 
                                 output_dir: Optional[str] = None) -> str:
        """
        Write comprehensive debug output for molecular analysis.
        
        Args:
            molbar: MolBar calculation results.
            mol: Molecular object with analysis data.
            output_dir (str, optional): Output directory. If None, auto-generates.
            
        Returns:
            str: Path to the created debug directory.
        """
        try:
            # Determine output directory
            if output_dir is None:
                if hasattr(mol, 'filepath') and mol.filepath:
                    output_dir = self.get_debug_path(mol.filepath)
                else:
                    output_dir = os.path.join(self.base_path, "molbar_debug_output")
                    
            if not output_dir:
                raise ValueError("Could not determine debug output directory")
                
            # Create debug directory
            self.create_debug_directory(output_dir)
            
            # Prepare and write debug data
            debug_data = self.prepare_molecular_debug_data(molbar, mol)
            self.write_debug_data(debug_data, output_dir)
            
            self.logger.debug(f"Comprehensive debug output written to: {output_dir}")
            return output_dir
            
        except Exception as e:
            self.logger.error(f"Error writing comprehensive debug output: {e}")
            raise


# Legacy function compatibility
def _mkdir_debug_path(debug_path: str) -> None:
    """Legacy function - creates directory for debug files."""
    debugger = MolBarDebugger()
    debugger.create_debug_directory(debug_path)

def _get_debug_path(filepath: str) -> Union[str, bool]:
    """Legacy function - returns debug file path."""
    debugger = MolBarDebugger()
    result = debugger.get_debug_path(filepath)
    return result if result is not None else False

def _print_debug_data(data: dict, debug_path: str) -> None:
    """Legacy function - writes debug JSON file."""
    debugger = MolBarDebugger()
    debugger.write_debug_data(data, debug_path)

def _prepare_debug_data(molbar, mol) -> dict:
    """Legacy function - prepares debug data."""
    debugger = MolBarDebugger()
    return debugger.prepare_molecular_debug_data(molbar, mol)

def _prepare_fragment_data(mol, fragID) -> dict:
    """Legacy function - prepares fragment data."""
    debugger = MolBarDebugger()
    return debugger._prepare_fragment_data(mol, fragID)
