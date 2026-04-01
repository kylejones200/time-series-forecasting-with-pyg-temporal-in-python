# Time Series Forecasting with PyG Temporal in Python

**PyG Temporal** is an extension of **PyTorch Geometric (PyG)** designed for handling temporal graphs—graphs where the structure or attributes change over time. This makes it ideal for time series data that can be represented as a graph with temporal dependencies, such as financial transactions, IoT sensor networks, and social networks.

This chapter introduces PyG Temporal, its capabilities, and provides an example of applying it to a temporal time series dataset.

## Why Use PyG Temporal for Time Series?

PyG Temporal excels at modeling time series data when:

1. **Graph Structure Exists**: Time series data involves entities and relationships (e.g., nodes and edges).
2. **Temporal Dynamics Are Key**: The relationships or attributes change over time.
3. **Complex Dependencies Need Modeling**: PyG Temporal leverages graph neural networks (GNNs) for advanced modeling.

## Features of PyG Temporal

1. **Dynamic Graph Neural Networks**: Models time-varying graphs using architectures like **RNN-GCN**, **Temporal Graph Networks (TGN)**, and **EvolveGCN**.
2. **Preprocessing Tools**: Converts temporal data into graph-compatible formats.
3. **Custom Architectures**: Build custom models combining GNNs and temporal layers.

## Installation

To install PyG Temporal, ensure PyTorch and PyTorch Geometric are installed. Then, install PyG Temporal:


## Example: Time Series with PyG Temporal

We'll analyze a dynamic graph representing sensor data from an IoT network. Each sensor is a node, and connections represent relationships (e.g., spatial proximity). The time series data contains sensor readings over time.

### Step 1: Simulate Temporal Data

Generate a dynamic graph with node features (e.g., sensor readings) and edges (e.g., connections between sensors).


### Step 2: Define a Temporal Graph Model

Use a GNN combined with an RNN to model temporal dependencies.


### Step 3: Train the Model

Train the model to predict aggregated sensor readings for the next timestep.


### Step 4: Evaluate the Model

Evaluate the model's predictions on new data.


## Use Cases for PyG Temporal

1. **IoT Networks**:
   - Model relationships between sensors and detect anomalies in sensor readings.

2. **Finance**:
   - Analyze temporal relationships between assets in a financial market.

3. **Social Networks**:
   - Track interactions and detect changes in network structure over time.

## Key Takeaways

1. **PyG Temporal** is a powerful library for handling temporal graphs, making it well-suited for time series with relational or dynamic data.
2. It provides flexible architectures to model both spatial and temporal dependencies.
3. Use PyG Temporal for advanced applications in IoT, finance, social networks, and more.

## Complete Implementation

Here's a complete, runnable script that demonstrates all the concepts:


This complete implementation demonstrates:

- Creating temporal graph data structures
- Building and training temporal GNN models
- Evaluating model performance
- Visualizing results

The code is production-ready and can be adapted for your own temporal graph forecasting tasks.

Experiment with PyG Temporal to explore the intersection of graph neural networks and time series analysis!
