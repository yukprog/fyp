import torch
from torchviz import make_dot
from code.siamese_network.modeling.model import TrainableSymmetricCrossAttentionFusionModel, HybridSSN, StructuralGNN_V2
from torch_geometric.data import Data
import os

"""
This script generates visual graphs of the neural network architectures using torchviz.
It creates visualizations for the HybridSSN and StructuralGNN_V2 models, showing
the flow of data and operations from input to output. This is useful for debugging,
understanding the model structure, and for inclusion in reports or presentations.
"""

print("Initializing models...")
ssn_model = HybridSSN()
gnn_model = StructuralGNN_V2(node_feature_dim=7, edge_feature_dim=2)
ssn_model.eval()
gnn_model.eval()

dummy_image = torch.randn(1, 1, 105, 105) 

dummy_graph = Data(
    x=torch.randn(15, 7),
    edge_index=torch.randint(0, 15, (2, 20)),
    edge_attr=torch.randn(20, 2),
    batch=torch.zeros(15, dtype=torch.long)
)

print("\nGenerating visualization for HybridSSN...")
ssn_embedding = ssn_model.forward_one(dummy_image)
ssn_viz = make_dot(ssn_embedding, params=dict(list(ssn_model.named_parameters()) + [('ssn_embedding', ssn_embedding)]))
ssn_viz.render("hybrid_ssn_model", format="png")
print(f"--> Saved HybridSSN model visualization to 'hybrid_ssn_model.png'")

print("\nGenerating visualization for StructuralGNN_V2...")
gnn_embedding = gnn_model(dummy_graph)
gnn_viz = make_dot(gnn_embedding, params=dict(list(gnn_model.named_parameters()) + [('gnn_embedding', gnn_embedding)]))
gnn_viz.render("structural_gnn_v2_model", format="png")
print(f"--> Saved StructuralGNN_V2 model visualization to 'structural_gnn_v2_model.png'")