import os
import pickle
import matplotlib.pyplot as plt
import networkx as nx

GRAPH_PKL_PATH = os.path.join("noderag_project", "cache", "graph.pkl")
OUTPUT_IMAGE = "knowledge_graph.png"

def main():
    print(f"Loading Graph from '{GRAPH_PKL_PATH}'...")
    if not os.path.exists(GRAPH_PKL_PATH):
        print(f"[ERROR] Graph file '{GRAPH_PKL_PATH}' not found. Please run build_noderag.py first.")
        return

    # Load graph using pickle
    with open(GRAPH_PKL_PATH, "rb") as f:
        G = pickle.load(f)
        
    print(f"Graph loaded successfully.")
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")

    # If the graph is huge, we will draw a subgraph of the most connected nodes to make it readable
    max_nodes_to_draw = 80
    if G.number_of_nodes() > max_nodes_to_draw:
        # Sort nodes by degree
        sorted_nodes = sorted(G.degree, key=lambda x: x[1], reverse=True)
        nodes_to_keep = [node for node, degree in sorted_nodes[:max_nodes_to_draw]]
        sub_G = G.subgraph(nodes_to_keep)
        print(f"Sampling top {max_nodes_to_draw} most connected nodes for readable visualization.")
    else:
        sub_G = G

    # Set up drawing parameters
    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(sub_G, k=0.15, iterations=50, seed=42)
    
    # Extract node colors based on types (if available) or degree
    node_colors = []
    for node in sub_G.nodes:
        node_type = sub_G.nodes[node].get("type", "entity")
        if node_type == "entity":
            node_colors.append("#3498db") # Light blue
        elif node_type == "relationship":
            node_colors.append("#2ecc71") # Green
        elif node_type == "high_level_element_title":
            node_colors.append("#e74c3c") # Red
        else:
            node_colors.append("#9b59b6") # Purple

    # Draw nodes
    nx.draw_networkx_nodes(
        sub_G, pos, 
        node_color=node_colors, 
        node_size=200, 
        alpha=0.85
    )
    
    # Draw edges
    nx.draw_networkx_edges(
        sub_G, pos, 
        width=1.0, 
        alpha=0.5, 
        edge_color="#7f8c8d"
    )
    
    # Draw labels
    from NodeRAG import NodeConfig
    from NodeRAG.storage import Mapper
    
    config = NodeConfig.from_main_folder("noderag_project")
    paths = [
        config.entities_path,
        config.relationship_path,
        config.semantic_units_path,
        config.attributes_path,
        config.high_level_elements_path,
        config.high_level_elements_titles_path
    ]
    existing_paths = [p for p in paths if os.path.exists(p)]
    mapper = Mapper(existing_paths)

    labels = {}
    for node in sub_G.nodes:
        label = None
        try:
            label = mapper.get(node, 'context')
        except Exception:
            pass
            
        if not label:
            label = sub_G.nodes[node].get('context') or sub_G.nodes[node].get('title')
            
        if not label:
            label = str(node)[:8] if len(str(node)) > 10 else str(node)
            
        if label and len(label) > 20:
            label = label[:17] + "..."
            
        labels[node] = label

    nx.draw_networkx_labels(
        sub_G, pos, 
        labels=labels, 
        font_size=7, 
        font_weight="bold",
        font_color="#2c3e50"
    )

    # Title & Legend
    plt.title("NodeRAG - Tech Company Knowledge Graph (Sample Subgraph)", fontsize=16, fontweight="bold", pad=20)
    plt.axis("off")
    plt.tight_layout()
    
    # Save image
    plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
    print(f"Successfully saved knowledge graph visualization to '{OUTPUT_IMAGE}'.")
    plt.show()

if __name__ == "__main__":
    main()
