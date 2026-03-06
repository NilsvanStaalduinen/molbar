"""
Unit and integration tests for the WBO model (DMPNN NumPy implementation).

This module contains comprehensive tests for the neural network components
used in weighted bond order prediction, including basic operations,
DMPNN layers, and the full classifier.
"""

import numpy as np
import pytest
from molbar.topology.wbo_model import (
    relu, linear, batch_norm, mlp_block,
    DMPNNLayerNumpy, DMPNNClassifierNumpy
)


class TestBasicOperations:
    """Test cases for basic neural network operations."""
    
    def test_relu_basic(self):
        """Test ReLU activation function."""
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        expected = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
        result = relu(x)
        np.testing.assert_array_equal(result, expected)
    
    def test_relu_multidimensional(self):
        """Test ReLU on multidimensional arrays."""
        x = np.array([[-1.0, 2.0], [3.0, -4.0]])
        expected = np.array([[0.0, 2.0], [3.0, 0.0]])
        result = relu(x)
        np.testing.assert_array_equal(result, expected)
    
    def test_linear_without_bias(self):
        """Test linear transformation without bias."""
        x = np.array([[1.0, 2.0]])  # (1, 2)
        W = np.array([[1.0, 0.5], [0.0, 1.0]])  # (2, 2)
        expected = np.array([[2.0, 2.0]])  # x @ W.T = [1*1+2*0.5, 1*0+2*1] = [2, 2]
        result = linear(x, W, b=None)
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_linear_with_bias(self):
        """Test linear transformation with bias."""
        x = np.array([[1.0, 2.0]])  # (1, 2)
        W = np.array([[1.0, 0.5], [0.0, 1.0]])  # (2, 2)
        b = np.array([0.1, 0.2])  # (2,)
        expected = np.array([[2.1, 2.2]])  # x @ W.T + b = [2.0, 2.0] + [0.1, 0.2]
        result = linear(x, W, b)
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_linear_batch(self):
        """Test linear transformation with batch input."""
        x = np.array([[1.0, 2.0], [3.0, 4.0]])  # (2, 2)
        W = np.array([[1.0, 0.5]])  # (1, 2)
        expected = np.array([[2.0], [5.0]])  # each row: [x1*1 + x2*0.5]
        result = linear(x, W, b=None)
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_batch_norm_basic(self):
        """Test batch normalization."""
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
        weight = np.array([1.0, 1.0, 1.0])  # (3,)
        bias = np.array([0.0, 0.0, 0.0])  # (3,)
        running_mean = np.array([2.5, 3.5, 4.5])  # (3,)
        running_var = np.array([2.25, 2.25, 2.25])  # (3,)
        
        result = batch_norm(x, weight, bias, running_mean, running_var)
        
        # Check that the result has the expected shape
        assert result.shape == (2, 3)
        # Check that it's using running statistics correctly
        expected = (x - running_mean) / np.sqrt(running_var + 1e-5)
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_batch_norm_with_weight_bias(self):
        """Test batch normalization with non-unit weight and non-zero bias."""
        x = np.array([[0.0, 1.0, 2.0]])  # (1, 3)
        weight = np.array([2.0, 2.0, 2.0])  # (3,)
        bias = np.array([1.0, 1.0, 1.0])  # (3,)
        running_mean = np.array([1.0, 1.0, 1.0])  # (3,)
        running_var = np.array([1.0, 1.0, 1.0])  # (3,)
        
        result = batch_norm(x, weight, bias, running_mean, running_var)
        
        # After normalization: (x - mean) / sqrt(var + eps) = (x - 1) / 1 = x - 1
        # After weight*2 + bias: 2*(x-1) + 1 = 2*x - 1
        expected = 2 * x - 1
        np.testing.assert_array_almost_equal(result, expected, decimal=4)
    
    def test_mlp_block(self):
        """Test MLP block: Linear->BatchNorm->ReLU->Linear."""
        x = np.array([[1.0, 2.0]])  # (1, 2)
        W1 = np.array([[1.0, 0.0], [0.0, 1.0]])  # (2, 2) - identity-like
        b1 = np.array([0.0, 0.0])  # (2,)
        bn1_w = np.array([1.0, 1.0])  # (2,)
        bn1_b = np.array([0.0, 0.0])  # (2,)
        bn1_mean = np.array([0.5, 1.0])  # (2,)
        bn1_var = np.array([1.0, 1.0])  # (2,)
        W2 = np.array([[0.5, 0.5]])  # (1, 2)
        b2 = np.array([0.0])  # (1,)
        
        result = mlp_block(x, W1, b1, bn1_w, bn1_b, bn1_mean, bn1_var, W2, b2, bn_eps=1e-5)
        
        # Should pass through the transformations and end up as (1, 1)
        assert result.shape == (1, 1)
        assert result[0, 0] >= 0  # After ReLU, should be non-negative


class TestDMPNNLayerNumpy:
    """Test cases for the DMPNN layer implementation."""
    
    @pytest.fixture
    def mock_weights(self):
        """Create mock weights for DMPNN layer."""
        hidden_dim = 4
        weights = {
            "convs.0.edge_batch_norm.weight": np.ones(hidden_dim),
            "convs.0.edge_batch_norm.bias": np.zeros(hidden_dim),
            "convs.0.edge_batch_norm.running_mean": np.zeros(hidden_dim),
            "convs.0.edge_batch_norm.running_var": np.ones(hidden_dim),
            "convs.0.mlp.0.weight": np.random.randn(hidden_dim, 3 * hidden_dim) * 0.1,
            "convs.0.mlp.0.bias": np.zeros(hidden_dim),
            "convs.0.mlp.1.weight": np.ones(hidden_dim),
            "convs.0.mlp.1.bias": np.zeros(hidden_dim),
            "convs.0.mlp.1.running_mean": np.zeros(hidden_dim),
            "convs.0.mlp.1.running_var": np.ones(hidden_dim),
            "convs.0.mlp.3.weight": np.random.randn(hidden_dim, hidden_dim) * 0.1,
            "convs.0.mlp.3.bias": np.zeros(hidden_dim),
        }
        return weights, hidden_dim
    
    def test_dmpnn_layer_initialization(self, mock_weights):
        """Test DMPNN layer initialization."""
        weights, hidden_dim = mock_weights
        
        layer = DMPNNLayerNumpy(hidden_dim, weights, "convs.0")
        
        assert layer.H == hidden_dim
        assert layer.edge_bn_w.shape == (hidden_dim,)
        assert layer.edge_bn_b.shape == (hidden_dim,)
        assert layer.edge_bn_mean.shape == (hidden_dim,)
        assert layer.edge_bn_var.shape == (hidden_dim,)
        assert layer.W1.shape == (hidden_dim, 3 * hidden_dim)
        assert layer.b1.shape == (hidden_dim,)
        assert layer.W2.shape == (hidden_dim, hidden_dim)
        assert layer.b2.shape == (hidden_dim,)
    
    def test_dmpnn_layer_forward_simple(self, mock_weights):
        """Test DMPNN layer forward pass with simple input."""
        weights, hidden_dim = mock_weights
        layer = DMPNNLayerNumpy(hidden_dim, weights, "convs.0")
        
        # Simple graph: 2 nodes, 1 edge (0->1)
        x = np.random.randn(2, hidden_dim)  # (N=2, H=4)
        edge_index = np.array([[0], [1]])  # (2, E=1)
        edge_attr = np.random.randn(1, hidden_dim)  # (E=1, H=4)
        
        result = layer.forward(x, edge_index, edge_attr)
        
        assert result.shape == (2, hidden_dim)
        # Node 0 should be unchanged (no incoming messages)
        np.testing.assert_array_equal(result[0], np.zeros(hidden_dim))
        # Node 1 should have received a message
        assert not np.allclose(result[1], np.zeros(hidden_dim))
    
    def test_dmpnn_layer_forward_bidirectional(self, mock_weights):
        """Test DMPNN layer with bidirectional edges."""
        weights, hidden_dim = mock_weights
        layer = DMPNNLayerNumpy(hidden_dim, weights, "convs.0")
        
        # Graph: 2 nodes with bidirectional edge
        x = np.random.randn(2, hidden_dim)
        edge_index = np.array([[0, 1], [1, 0]])  # bidirectional
        edge_attr = np.random.randn(2, hidden_dim)
        
        result = layer.forward(x, edge_index, edge_attr)
        
        assert result.shape == (2, hidden_dim)
        # Both nodes should have received messages
        assert not np.allclose(result[0], np.zeros(hidden_dim))
        assert not np.allclose(result[1], np.zeros(hidden_dim))
    
    def test_dmpnn_layer_aggregation(self, mock_weights):
        """Test message aggregation in DMPNN layer."""
        weights, hidden_dim = mock_weights
        layer = DMPNNLayerNumpy(hidden_dim, weights, "convs.0")
        
        # Graph: 3 nodes, node 2 receives from both 0 and 1
        x = np.random.randn(3, hidden_dim)
        edge_index = np.array([[0, 1], [2, 2]])  # 0->2, 1->2
        edge_attr = np.random.randn(2, hidden_dim)
        
        result = layer.forward(x, edge_index, edge_attr)
        
        assert result.shape == (3, hidden_dim)
        # Nodes 0 and 1 should be unchanged
        np.testing.assert_array_equal(result[0], np.zeros(hidden_dim))
        np.testing.assert_array_equal(result[1], np.zeros(hidden_dim))
        # Node 2 should have aggregated messages from both 0 and 1
        assert not np.allclose(result[2], np.zeros(hidden_dim))


class TestDMPNNClassifierNumpy:
    """Test cases for the full DMPNN classifier."""
    
    @pytest.fixture
    def mock_config(self):
        """Create mock configuration for DMPNN classifier."""
        return self._create_test_config()
    
    def _create_test_config(self):
        """Helper method to create a fresh test configuration."""
        hidden_dim = 8
        node_feat_dim = 4
        edge_feat_dim = 3
        num_layers = 2
        
        # Generate random weights for all components
        weights = {}
        
        # Threshold
        weights["thr"] = 0.5
        
        # Node embedding
        weights["node_embedding.0.weight"] = np.random.randn(hidden_dim, node_feat_dim) * 0.1
        weights["node_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.weight"] = np.ones(hidden_dim)
        weights["node_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_var"] = np.ones(hidden_dim)
        weights["node_embedding.1.num_batches_tracked"] = 1000
        
        # Edge embedding
        weights["edge_embedding.0.weight"] = np.random.randn(hidden_dim, edge_feat_dim) * 0.1
        weights["edge_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.weight"] = np.ones(hidden_dim)
        weights["edge_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_var"] = np.ones(hidden_dim)
        weights["edge_embedding.1.num_batches_tracked"] = 1000
        
        # Conv layers
        for i in range(num_layers):
            weights[f"convs.{i}.edge_batch_norm.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.num_batches_tracked"] = 1000
            weights[f"convs.{i}.mlp.0.weight"] = np.random.randn(hidden_dim, 3 * hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.0.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.1.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.1.num_batches_tracked"] = 1000
            weights[f"convs.{i}.mlp.3.weight"] = np.random.randn(hidden_dim, hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.3.bias"] = np.zeros(hidden_dim)
            
            # Post layer norms
            weights[f"batch_norms.{i}.weight"] = np.ones(hidden_dim)
            weights[f"batch_norms.{i}.bias"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_mean"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_var"] = np.ones(hidden_dim)
            weights[f"batch_norms.{i}.num_batches_tracked"] = 1000
        
        # Edge predictor
        weights["edge_predictor.0.weight"] = np.random.randn(hidden_dim, 2 * hidden_dim) * 0.1
        weights["edge_predictor.0.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.weight"] = np.ones(hidden_dim)
        weights["edge_predictor.1.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_var"] = np.ones(hidden_dim)
        weights["edge_predictor.1.num_batches_tracked"] = 1000
        weights["edge_predictor.3.weight"] = np.random.randn(1, hidden_dim) * 0.1
        weights["edge_predictor.3.bias"] = np.array([0.0])
        
        config = {
            "model": {
                "type": "dmpnn",
                "hidden_dim": hidden_dim,
                "node_feature_dim": node_feat_dim,
                "edge_feature_dim": edge_feat_dim,
                "num_conv_layers": num_layers,
                "bn_eps": 1e-5,
                "weights": weights
            }
        }
        
        return config
    
    def test_classifier_initialization(self, mock_config):
        """Test DMPNN classifier initialization."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        assert classifier.H == 8
        assert classifier.Fn == 4
        assert classifier.Fe == 3
        assert classifier.L == 2
        assert len(classifier.convs) == 2
        assert len(classifier.post_bn_w) == 2
        assert len(classifier.post_bn_b) == 2
    
    def test_classifier_invalid_config(self):
        """Test classifier with invalid configuration."""
        # Missing model section
        with pytest.raises(ValueError, match="config.*model.*must exist"):
            DMPNNClassifierNumpy({})
        
        # Wrong model type
        invalid_config = {"model": {"type": "invalid"}}
        with pytest.raises(ValueError, match="type.*dmpnn"):
            DMPNNClassifierNumpy(invalid_config)
    
    def test_node_embedding(self, mock_config):
        """Test node embedding functionality."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Test node features
        x = np.random.randn(3, 4)  # 3 nodes, 4 features each
        result = classifier._node_embed(x)
        
        assert result.shape == (3, 8)  # 3 nodes, 8 hidden dimensions
        assert np.all(result >= 0)  # After ReLU, should be non-negative
    
    def test_edge_embedding(self, mock_config):
        """Test edge embedding functionality."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Test edge features
        edge_attr = np.random.randn(2, 3)  # 2 edges, 3 features each
        result = classifier._edge_embed(edge_attr)
        
        assert result.shape == (2, 8)  # 2 edges, 8 hidden dimensions
        assert np.all(result >= 0)  # After ReLU, should be non-negative
    
    def test_forward_simple_graph(self, mock_config):
        """Test forward pass on a simple graph."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Simple graph: 2 nodes, 1 edge
        x = np.random.randn(2, 4)  # node features
        edge_index = np.array([[0], [1]])  # edge 0->1
        edge_attr = np.random.randn(1, 3)  # edge features
        
        logits = classifier.forward(x, edge_index, edge_attr)
        
        assert logits.shape == (1,)  # 1 edge
        assert isinstance(logits[0], (float, np.floating))
    
    def test_forward_complex_graph(self, mock_config):
        """Test forward pass on a more complex graph."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Graph with 4 nodes and 3 edges
        x = np.random.randn(4, 4)
        edge_index = np.array([[0, 1, 2], [1, 2, 3]])  # 0->1, 1->2, 2->3
        edge_attr = np.random.randn(3, 3)
        
        logits = classifier.forward(x, edge_index, edge_attr)
        
        assert logits.shape == (3,)  # 3 edges
        assert all(isinstance(logit, (float, np.floating)) for logit in logits)
    
    def test_predict_functionality(self, mock_config):
        """Test prediction with threshold."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Simple graph
        x = np.random.randn(2, 4)
        edge_index = np.array([[0], [1]])
        edge_attr = np.random.randn(1, 3)
        
        predictions, probs = classifier.predict(x, edge_index, edge_attr)
        
        assert predictions.shape == (1,)
        assert predictions[0] in [0.0, 1.0]  # Should be binary
        assert predictions.dtype == np.float32
        assert probs.shape == (1,)
        assert 0.0 <= probs[0] <= 1.0  # Should be probability
    
    def test_predict_multiple_edges(self, mock_config):
        """Test prediction on multiple edges."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Graph with multiple edges
        x = np.random.randn(3, 4)
        edge_index = np.array([[0, 1], [1, 2]])  # 2 edges
        edge_attr = np.random.randn(2, 3)
        
        predictions, _ = classifier.predict(x, edge_index, edge_attr)
        
        assert predictions.shape == (2,)
        assert all(p in [0.0, 1.0] for p in predictions)
    
    def test_bidirectional_edge_handling(self, mock_config):
        """Test that bidirectional edges are handled correctly."""
        classifier = DMPNNClassifierNumpy(mock_config)
        
        # Test with single undirected edge (should create bidirectional internally)
        x = np.random.randn(2, 4)
        edge_index = np.array([[0], [1]])  # single directed edge
        edge_attr = np.random.randn(1, 3)
        
        logits = classifier.forward(x, edge_index, edge_attr)
        
        # The model should internally create bidirectional edges and average results
        assert logits.shape == (1,)


class TestWboModelIntegration:
    """Integration tests for the WBO model components."""
    
    def _create_test_config(self):
        """Helper method to create a fresh test configuration."""
        hidden_dim = 8
        node_feat_dim = 4
        edge_feat_dim = 3
        num_layers = 2
        
        # Generate random weights for all components
        weights = {}
        
        # Threshold
        weights["thr"] = 0.5
        
        # Node embedding
        weights["node_embedding.0.weight"] = np.random.randn(hidden_dim, node_feat_dim) * 0.1
        weights["node_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.weight"] = np.ones(hidden_dim)
        weights["node_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_var"] = np.ones(hidden_dim)
        weights["node_embedding.1.num_batches_tracked"] = 1000
        
        # Edge embedding
        weights["edge_embedding.0.weight"] = np.random.randn(hidden_dim, edge_feat_dim) * 0.1
        weights["edge_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.weight"] = np.ones(hidden_dim)
        weights["edge_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_var"] = np.ones(hidden_dim)
        weights["edge_embedding.1.num_batches_tracked"] = 1000
        
        # Conv layers
        for i in range(num_layers):
            weights[f"convs.{i}.edge_batch_norm.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.num_batches_tracked"] = 1000
            weights[f"convs.{i}.mlp.0.weight"] = np.random.randn(hidden_dim, 3 * hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.0.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.1.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.1.num_batches_tracked"] = 1000
            weights[f"convs.{i}.mlp.3.weight"] = np.random.randn(hidden_dim, hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.3.bias"] = np.zeros(hidden_dim)
            
            # Post layer norms
            weights[f"batch_norms.{i}.weight"] = np.ones(hidden_dim)
            weights[f"batch_norms.{i}.bias"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_mean"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_var"] = np.ones(hidden_dim)
            weights[f"batch_norms.{i}.num_batches_tracked"] = 1000
        
        # Edge predictor
        weights["edge_predictor.0.weight"] = np.random.randn(hidden_dim, 2 * hidden_dim) * 0.1
        weights["edge_predictor.0.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.weight"] = np.ones(hidden_dim)
        weights["edge_predictor.1.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_var"] = np.ones(hidden_dim)
        weights["edge_predictor.1.num_batches_tracked"] = 1000
        weights["edge_predictor.3.weight"] = np.random.randn(1, hidden_dim) * 0.1
        weights["edge_predictor.3.bias"] = np.array([0.0])
        
        config = {
            "model": {
                "type": "dmpnn",
                "hidden_dim": hidden_dim,
                "node_feature_dim": node_feat_dim,
                "edge_feature_dim": edge_feat_dim,
                "num_conv_layers": num_layers,
                "bn_eps": 1e-5,
                "weights": weights
            }
        }
        
        return config
    
    def test_end_to_end_pipeline(self):
        """Test complete end-to-end pipeline."""
        config = self._create_test_config()
        classifier = DMPNNClassifierNumpy(config)
        
        # Create a realistic molecular graph
        # Molecule with 5 atoms and 4 bonds (like butane)
        x = np.random.randn(5, 4)  # 5 atoms with 4 features each
        edge_index = np.array([
            [0, 1, 2, 3],  # source atoms
            [1, 2, 3, 4]   # target atoms
        ])
        edge_attr = np.random.randn(4, 3)  # 4 bonds with 3 features each
        
        # Test forward pass
        logits = classifier.forward(x, edge_index, edge_attr)
        assert logits.shape == (4,)
        
        # Test predictions
        predictions, probs_from_predict = classifier.predict(x, edge_index, edge_attr)
        assert predictions.shape == (4,)
        assert all(p in [0.0, 1.0] for p in predictions)
        
        # Test that predictions are consistent with logits
        probs = 1.0 / (1.0 + np.exp(-logits))
        expected_predictions = (probs > classifier.thr).astype(np.float32)
        np.testing.assert_array_equal(predictions, expected_predictions)
        np.testing.assert_array_almost_equal(probs_from_predict, probs)
    
    def test_different_threshold_values(self):
        """Test behavior with different threshold values."""
        # Test with low threshold
        config_low = self._create_test_config()
        config_low["model"]["weights"]["thr"] = 0.1
        classifier_low = DMPNNClassifierNumpy(config_low)
        
        # Test with high threshold
        config_high = self._create_test_config()
        config_high["model"]["weights"]["thr"] = 0.9
        classifier_high = DMPNNClassifierNumpy(config_high)
        
        # Same input
        x = np.random.randn(2, 4)
        edge_index = np.array([[0], [1]])
        edge_attr = np.random.randn(1, 3)
        
        pred_low = classifier_low.predict(x, edge_index, edge_attr)
        pred_high = classifier_high.predict(x, edge_index, edge_attr)
        
        # Low threshold should be more likely to predict positive
        # High threshold should be more likely to predict negative
        assert pred_low[0] >= pred_high[0]
    
    def test_consistency_across_calls(self):
        """Test that multiple calls with same input give same results."""
        config = self._create_test_config()
        classifier = DMPNNClassifierNumpy(config)
        
        x = np.random.randn(3, 4)
        edge_index = np.array([[0, 1], [1, 2]])
        edge_attr = np.random.randn(2, 3)
        
        # Multiple calls should give same results
        logits1 = classifier.forward(x, edge_index, edge_attr)
        logits2 = classifier.forward(x, edge_index, edge_attr)
        
        np.testing.assert_array_equal(logits1, logits2)
        
        pred1 = classifier.predict(x, edge_index, edge_attr)
        pred2 = classifier.predict(x, edge_index, edge_attr)
        
        np.testing.assert_array_equal(pred1, pred2)
    
    def test_edge_case_empty_graph(self):
        """Test behavior with empty graph."""
        config = self._create_test_config()
        classifier = DMPNNClassifierNumpy(config)
        
        # Empty graph (no edges)
        x = np.random.randn(2, 4)  # Still have nodes
        edge_index = np.array([[], []]).reshape(2, 0)  # No edges
        edge_attr = np.array([]).reshape(0, 3)  # No edge features
        
        logits = classifier.forward(x, edge_index, edge_attr)
        predictions, probs = classifier.predict(x, edge_index, edge_attr)
        
        assert logits.shape == (0,)
        assert predictions.shape == (0,)
        assert probs.shape == (0,)
    
    def test_single_node_graph(self):
        """Test behavior with single node (no edges possible)."""
        config = self._create_test_config()
        classifier = DMPNNClassifierNumpy(config)
        
        # Single node, no edges
        x = np.random.randn(1, 4)
        edge_index = np.array([[], []]).reshape(2, 0)
        edge_attr = np.array([]).reshape(0, 3)
        
        logits = classifier.forward(x, edge_index, edge_attr)
        predictions, probs = classifier.predict(x, edge_index, edge_attr)
        
        assert logits.shape == (0,)
        assert predictions.shape == (0,)
        assert probs.shape == (0,)
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        config = self._create_test_config()
        classifier = DMPNNClassifierNumpy(config)
        
        # Test with very large values
        x_large = np.random.randn(2, 4) * 100
        edge_index = np.array([[0], [1]])
        edge_attr = np.random.randn(1, 3) * 100
        
        logits_large = classifier.forward(x_large, edge_index, edge_attr)
        pred_large = classifier.predict(x_large, edge_index, edge_attr)
        
        # Should not produce NaN or inf
        assert np.all(np.isfinite(logits_large))
        assert np.all(np.isfinite(pred_large))
        
        # Test with very small values
        x_small = np.random.randn(2, 4) * 1e-6
        edge_attr_small = np.random.randn(1, 3) * 1e-6
        
        logits_small = classifier.forward(x_small, edge_index, edge_attr_small)
        pred_small = classifier.predict(x_small, edge_index, edge_attr_small)
        
        assert np.all(np.isfinite(logits_small))
        assert np.all(np.isfinite(pred_small))


class TestConfigurationVariations:
    """Test different configuration variations."""
    
    def test_different_dimensions(self):
        """Test with different dimensional configurations."""
        configs = [
            (4, 2, 2, 1),  # small
            (16, 8, 4, 3), # medium
            (32, 16, 8, 5) # large
        ]
        
        for hidden_dim, node_feat_dim, edge_feat_dim, num_layers in configs:
            config = self._create_config(hidden_dim, node_feat_dim, edge_feat_dim, num_layers)
            
            classifier = DMPNNClassifierNumpy(config)
            
            # Test basic functionality
            x = np.random.randn(3, node_feat_dim)
            edge_index = np.array([[0, 1], [1, 2]])
            edge_attr = np.random.randn(2, edge_feat_dim)
            
            logits = classifier.forward(x, edge_index, edge_attr)
            predictions, _ = classifier.predict(x, edge_index, edge_attr)
            
            assert logits.shape == (2,)
            assert predictions.shape == (2,)
    
    def _create_config(self, hidden_dim, node_feat_dim, edge_feat_dim, num_layers):
        """Helper to create configuration with given dimensions."""
        weights = {"thr": 0.5}
        
        # Node embedding
        weights["node_embedding.0.weight"] = np.random.randn(hidden_dim, node_feat_dim) * 0.1
        weights["node_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.weight"] = np.ones(hidden_dim)
        weights["node_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["node_embedding.1.running_var"] = np.ones(hidden_dim)
        
        # Edge embedding
        weights["edge_embedding.0.weight"] = np.random.randn(hidden_dim, edge_feat_dim) * 0.1
        weights["edge_embedding.0.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.weight"] = np.ones(hidden_dim)
        weights["edge_embedding.1.bias"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_embedding.1.running_var"] = np.ones(hidden_dim)
        
        # Conv layers
        for i in range(num_layers):
            weights[f"convs.{i}.edge_batch_norm.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.edge_batch_norm.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.0.weight"] = np.random.randn(hidden_dim, 3 * hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.0.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.weight"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.1.bias"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_mean"] = np.zeros(hidden_dim)
            weights[f"convs.{i}.mlp.1.running_var"] = np.ones(hidden_dim)
            weights[f"convs.{i}.mlp.3.weight"] = np.random.randn(hidden_dim, hidden_dim) * 0.1
            weights[f"convs.{i}.mlp.3.bias"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.weight"] = np.ones(hidden_dim)
            weights[f"batch_norms.{i}.bias"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_mean"] = np.zeros(hidden_dim)
            weights[f"batch_norms.{i}.running_var"] = np.ones(hidden_dim)
        
        # Edge predictor
        weights["edge_predictor.0.weight"] = np.random.randn(hidden_dim, 2 * hidden_dim) * 0.1
        weights["edge_predictor.0.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.weight"] = np.ones(hidden_dim)
        weights["edge_predictor.1.bias"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_mean"] = np.zeros(hidden_dim)
        weights["edge_predictor.1.running_var"] = np.ones(hidden_dim)
        weights["edge_predictor.3.weight"] = np.random.randn(1, hidden_dim) * 0.1
        weights["edge_predictor.3.bias"] = np.array([0.0])
        
        return {
            "model": {
                "type": "dmpnn",
                "hidden_dim": hidden_dim,
                "node_feature_dim": node_feat_dim,
                "edge_feature_dim": edge_feat_dim,
                "num_conv_layers": num_layers,
                "bn_eps": 1e-5,
                "weights": weights
            }
        }
    
    def test_parameter_types_and_dtypes(self):
        """Test that parameters have correct types and dtypes."""
        config = self._create_config(8, 4, 3, 2)  # Use the existing helper method
        classifier = DMPNNClassifierNumpy(config)
        
        # Check that all weights are numpy arrays with float32 dtype
        assert isinstance(classifier.ne_W, np.ndarray)
        assert classifier.ne_W.dtype == np.float32
        
        assert isinstance(classifier.ee_W, np.ndarray)
        assert classifier.ee_W.dtype == np.float32
        
        for conv in classifier.convs:
            assert isinstance(conv.W1, np.ndarray)
            assert conv.W1.dtype == np.float32
            assert isinstance(conv.W2, np.ndarray)
            assert conv.W2.dtype == np.float32
        
        assert isinstance(classifier.ep_W1, np.ndarray)
        assert classifier.ep_W1.dtype == np.float32
        assert isinstance(classifier.ep_W2, np.ndarray)
        assert classifier.ep_W2.dtype == np.float32
