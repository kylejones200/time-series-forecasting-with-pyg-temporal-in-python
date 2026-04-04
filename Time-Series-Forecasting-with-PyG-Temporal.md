# Time Series Forecasting with PyG Temporal in Python

**⚠️ Requires**: `torch-geometric-temporal` library

## Introduction

**PyG Temporal** is an extension of **PyTorch Geometric (PyG)** designed for handling temporal graphs — graphs where the structure or attributes change over time. This makes it ideal for time series data that can be represented as a graph with temporal dependencies, such as financial transactions, IoT sensor networks, and social networks.

## Installation

```bash
pip install torch-geometric-temporal
```

## Why Use PyG Temporal for Time Series?

PyG Temporal excels at modeling time series data when:

1. **Graph Structure Exists**: Time series data involves entities and relationships (e.g., nodes and edges)
2. **Temporal Dynamics Are Key**: The relationships or attributes change over time
3. **Complex Dependencies Need Modeling**: PyG Temporal leverages graph neural networks (GNNs) for advanced modeling

## Features of PyG Temporal

1. **Dynamic Graph Neural Networks**: Models time-varying graphs using architectures like **RNN-GCN**, **Temporal Graph Networks (TGN)**, and **EvolveGCN**
2. **Preprocessing Tools**: Converts temporal data into graph-compatible formats
3. **Custom Architectures**: Build custom models combining GNNs and temporal layers

## Example: IoT Sensor Network

We'll analyze a dynamic graph representing sensor data from an IoT network. Each sensor is a node, and connections represent relationships (e.g., spatial proximity).

### Step 1: Simulate Temporal Data

```python
import numpy as np
import torch
from torch_geometric_temporal.signal import DynamicGraphTemporalSignal

# Simulate temporal data
np.random.seed(42)

# Define the graph structure
n_nodes = 5
n_timesteps = 20

# Edges remain static (fully connected graph)
edges = np.array([[i, j] for i in range(n_nodes) for j in range(n_nodes) if i != j]).T

# Generate node features (random sensor readings over time)
features = [np.random.rand(n_nodes, 1) for _ in range(n_timesteps)]

# Generate edge weights (random but fixed over time)
edge_weights = [np.random.rand(edges.shape[1]) for _ in range(n_timesteps)]

# Create a dynamic temporal graph
data = DynamicGraphTemporalSignal(
    edge_indices=[torch.tensor(edges, dtype=torch.long) for _ in range(n_timesteps)],
    edge_weights=[torch.tensor(w, dtype=torch.float) for w in edge_weights],
    features=[torch.tensor(f, dtype=torch.float) for f in features],
    targets=[torch.tensor(f.sum(axis=0), dtype=torch.float) for f in features],
)
```

### Step 2: Define a Temporal Graph Model

```python
from torch_geometric_temporal.nn.recurrent import GConvLSTM
import torch.nn.functional as F
from torch.nn import Linear

# Define the model
class TemporalGNN(torch.nn.Module):
    def __init__(self, node_features, hidden_features, output_features):
        super(TemporalGNN, self).__init__()
        self.recurrent = GConvLSTM(node_features, hidden_features, 1)
        self.linear = Linear(hidden_features, output_features)

    def forward(self, x, edge_index, edge_weight, h):
        h = self.recurrent(x, edge_index, edge_weight, h)
        return self.linear(h), h
```

### Step 3: Train the Model

```python
# Initialize the model
model = TemporalGNN(node_features=1, hidden_features=16, output_features=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.MSELoss()

# Training loop
epochs = 50
for epoch in range(epochs):
    h = None  # Initial hidden state
    total_loss = 0

    for time, snapshot in enumerate(data):
        x, edge_index, edge_weight, target = (
            snapshot.x,
            snapshot.edge_index,
            snapshot.edge_weight,
            snapshot.y,
        )

        # Forward pass
        output, h = model(x, edge_index, edge_weight, h)
        loss = criterion(output, target)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")
```

### Step 4: Evaluate the Model

```python
import matplotlib.pyplot as plt

# Predict and compare with ground truth
model.eval()
with torch.no_grad():
    h = None
    predictions = []
    targets = []

    for snapshot in data:
        x, edge_index, edge_weight, target = (
            snapshot.x,
            snapshot.edge_index,
            snapshot.edge_weight,
            snapshot.y,
        )
        output, h = model(x, edge_index, edge_weight, h)
        predictions.append(output.numpy())
        targets.append(target.numpy())

# Plot predictions vs targets
plt.plot(np.array(targets).flatten(), label="Ground Truth")
plt.plot(np.array(predictions).flatten(), label="Predictions", linestyle="--")
plt.title("Predictions vs Ground Truth")
plt.xlabel("Timestep")
plt.ylabel("Aggregated Sensor Reading")
plt.legend()
plt.grid()
plt.savefig("temporal_gnn_predictions.png")
plt.show()
```

## Use Cases for PyG Temporal

### IoT Networks
Model relationships between sensors and detect anomalies in sensor readings.

### Finance
Analyze temporal relationships between assets in a financial market.

### Social Networks
Track interactions and detect changes in network structure over time.

## Key Takeaways

1. **PyG Temporal** is powerful for handling temporal graphs with relational/dynamic data
2. Provides flexible architectures to model both spatial and temporal dependencies
3. Ideal for advanced applications in IoT, finance, social networks

Experiment with PyG Temporal to explore the intersection of graph neural networks and time series analysis!

## Resources

- **PyG Temporal Documentation**: https://pytorch-geometric-temporal.readthedocs.io/
- **PyTorch Geometric**: https://pytorch-geometric.readthedocs.io/
- **GNN Tutorial**: https://distill.pub/2021/gnn-intro/

---

**Note**: Requires understanding of graph theory and neural networks. Start with simpler time series methods if new to GNNs.
