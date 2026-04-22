# code/demo/util/converti.py
import torch

from code.utils.create_graphs import create_graph_from_skeleton
from code.siamese_network.data_handling.normalize_img import process_and_save_image

def convert_image_to_graph(image_path, normal_image_path, graph_path):
    normalized = process_and_save_image(image_path, normal_image_path, 128)
    graph = create_graph_from_skeleton(normal_image_path, k_neighbors=5)

    if graph:
        torch.save(graph, graph_path)