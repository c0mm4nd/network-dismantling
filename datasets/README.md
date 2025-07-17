# Dataset Description

## Review

> Artime, O., Grassia, M., De Domenico, M. et al. Robustness and resilience of complex networks. Nat Rev Phys (2024). https://doi.org/10.1038/s42254-023-00676-y

https://github.com/NetworkDismantling/review/tree/main/dataset/test_review

Process scripts:

```python
import os
import graph_tool as gt
import networkx as nx
os.makedirs("dataset/test_graphml", exist_ok=True)
# convert the datasets from gt version to networkx version

for file in os.listdir("dataset/test_review"):
    if file.endswith(".gt.xz"):
        g = gt.load_graph(os.path.join("dataset/test_review", file), fmt="gt")
        output_file = os.path.join("dataset/test_graphml", file.replace(".gt.xz", ".graphml"))
        g.save(output_file, fmt="graphml")
        print(f"Converted {file} to {output_file}")
```

```python
import os
import pickle
import lzma
import networkx as nx
import multiprocessing as mp

os.makedirs("datasets", exist_ok=True)

# run with multi processing
def convert_file(file):
    if file.endswith(".graphml"):
        G = nx.read_graphml(os.path.join("graphml_datasets", file))

        print(f"Converting {file} with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
        print(type(G))

        output_file = os.path.join("datasets", file.replace(".graphml", ".pkl.xz"))

        with lzma.open(output_file, "wb") as f:
            pickle.dump(G, f)

        print(f"Converted {file} to {output_file}")

if __name__ == "__main__":
    files = [f for f in os.listdir("graphml_datasets") if f.endswith(".graphml")]
    with mp.Pool() as pool:
        pool.map(convert_file, files)
```
