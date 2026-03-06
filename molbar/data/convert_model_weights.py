import torch
import json
from pathlib import Path

def convert_model_to_json(model_path, config_path):
    """
    Load a PyTorch model and update the config.json file with new weights.
    
    Args:
        model_path: Path to the .pt model file
        config_path: Path to the config.json file to update
    """
    # Load the PyTorch model
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Extract state_dict (weights)
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            # Assume the entire dict is the state_dict
            state_dict = checkpoint
    else:
        # If it's a model object directly
        state_dict = checkpoint.state_dict()
    
    print(f"Found {len(state_dict)} weight tensors")
    
    # Convert tensors to lists
    weights_dict = {}
    for key, tensor in state_dict.items():
        print(f"Converting {key} with shape {tensor.shape}")
        # Convert tensor to nested list
        weights_dict[key] = tensor.tolist()
    
    # Load existing config.json
    print(f"\nLoading existing config from {config_path}...")
    with open(config_path, 'r') as f:
        config_data = json.load(f)
    
    # Update the weights in the model section
    if "model" not in config_data:
        config_data["model"] = {}
    
    config_data["model"]["weights"] = weights_dict
    
    # Save updated config back to file
    print(f"\nUpdating config.json with new weights...")
    with open(config_path, 'w') as f:
        json.dump(config_data, f, indent=4)
    
    print(f"Successfully updated config.json with {len(weights_dict)} weight tensors")
    
    # Print summary statistics
    total_params = sum(tensor.numel() for tensor in state_dict.values())
    print(f"\nSummary:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Weight keys: {list(weights_dict.keys())[:5]}..." if len(weights_dict) > 5 else f"  Weight keys: {list(weights_dict.keys())}")

if __name__ == "__main__":
    # Set paths
    script_dir = Path(__file__).parent
    model_path = script_dir / "model.pt"
    config_path = script_dir / "config.json"
    
    # Check if model file exists
    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}")
        print("Please ensure model.pt exists in the same directory as this script.")
        exit(1)
    
    # Check if config file exists
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        print("Please ensure config.json exists in the same directory as this script.")
        exit(1)
    
    # Convert and update config
    convert_model_to_json(model_path, config_path)