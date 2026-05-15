"""Generated from Jupyter notebook: torch_geometric_temporal

Magics and shell lines are commented out. Run with a normal Python interpreter."""


# --- code cell ---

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
    targets=[
        torch.tensor(f.sum(axis=0), dtype=torch.float) for f in features
    ],  # Sum of sensor readings
)

import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric_temporal.nn.recurrent import GConvLSTM


# Define the model
class TemporalGNN(torch.nn.Module):
    def __init__(self, node_features, hidden_features, output_features):
        super().__init__()
        self.recurrent = GConvLSTM(node_features, hidden_features, 1)
        self.linear = Linear(hidden_features, output_features)

    def forward(self, x, edge_index, edge_weight, h):
        h = self.recurrent(x, edge_index, edge_weight, h)
        return self.linear(h), h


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
    print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

# Generate test data
test_features = [np.random.rand(n_nodes, 1) for _ in range(n_timesteps)]
test_data = DynamicGraphTemporalSignal(
    edge_indices=data.edge_indices,
    edge_weights=data.edge_weights,
    features=[torch.tensor(f, dtype=torch.float) for f in test_features],
    targets=[torch.tensor(f.sum(axis=0), dtype=torch.float) for f in test_features],
)
# Predict and compare with ground truth
model.eval()
with torch.no_grad():
    h = None
    predictions = []
    targets = []
    for snapshot in test_data:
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
import matplotlib.pyplot as plt

plt.plot(np.array(targets).flatten(), label="Ground Truth")
plt.plot(np.array(predictions).flatten(), label="Predictions", linestyle="--")
plt.title("Predictions vs Ground Truth")
plt.xlabel("Timestep")
plt.ylabel("Aggregated Sensor Reading")
plt.legend()
plt.grid()
plt.savefig("temporal_gnn_predictions.png")
plt.show()


# --- code cell ---

# ! pip install torch_geometric torch-geometric-temporal  # Jupyter-only


# --- code cell ---

import torch
import torch_geometric
import torch_geometric_temporal

print(f"PyTorch version: {torch.__version__}")
print(f"PyG version: {torch_geometric.__version__}")
print(f"PyG Temporal version: {torch_geometric_temporal.__version__}")


# --- code cell ---

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric_temporal.nn.recurrent import A3TGCN2
from torch_geometric_temporal.signal import temporal_signal_split

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
shuffle = True
batch_size = 32


from torch_geometric_temporal.dataset import METRLADatasetLoader

loader = METRLADatasetLoader()
dataset = loader.get_dataset(num_timesteps_in=12, num_timesteps_out=12)

# Split dataset
train_dataset, test_dataset = temporal_signal_split(dataset, train_ratio=0.8)

# Create data loaders
train_input = np.array(train_dataset.features)
train_target = np.array(train_dataset.targets)
train_x_tensor = torch.from_numpy(train_input).type(torch.FloatTensor).to(DEVICE)
train_target_tensor = torch.from_numpy(train_target).type(torch.FloatTensor).to(DEVICE)
train_dataset_new = torch.utils.data.TensorDataset(train_x_tensor, train_target_tensor)
train_loader = torch.utils.data.DataLoader(
    train_dataset_new, batch_size=batch_size, shuffle=shuffle, drop_last=True
)

# Similarly for test data
test_input = np.array(test_dataset.features)
test_target = np.array(test_dataset.targets)
test_x_tensor = torch.from_numpy(test_input).type(torch.FloatTensor).to(DEVICE)
test_target_tensor = torch.from_numpy(test_target).type(torch.FloatTensor).to(DEVICE)
test_dataset_new = torch.utils.data.TensorDataset(test_x_tensor, test_target_tensor)
test_loader = torch.utils.data.DataLoader(
    test_dataset_new, batch_size=batch_size, shuffle=shuffle, drop_last=True
)


class TemporalGNN(torch.nn.Module):
    def __init__(self, node_features, periods, batch_size):
        super().__init__()
        self.tgnn = A3TGCN2(
            in_channels=node_features,
            out_channels=32,
            periods=periods,
            batch_size=batch_size,
        )
        self.linear = torch.nn.Linear(32, periods)

    def forward(self, x, edge_index):
        h = self.tgnn(x, edge_index)
        h = F.relu(h)
        h = self.linear(h)
        return h


# Create model and optimizer
model = TemporalGNN(node_features=2, periods=12, batch_size=batch_size).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.MSELoss()

# Get static edge index
for snapshot in train_dataset:
    static_edge_index = snapshot.edge_index.to(DEVICE)
    break

# Training loop
model.train()
for epoch in range(1):
    step = 0
    loss_list = []
    for encoder_inputs, labels in train_loader:
        y_hat = model(encoder_inputs, static_edge_index)
        loss = loss_fn(y_hat, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        step += 1
        loss_list.append(loss.item())
        if step % 100 == 0:
            print(f"Step {step}, Loss: {sum(loss_list) / len(loss_list):.4f}")
    print(f"Epoch {epoch} train RMSE: {sum(loss_list) / len(loss_list):.4f}")


model.eval()
total_loss = []
with torch.no_grad():
    for encoder_inputs, labels in test_loader:
        y_hat = model(encoder_inputs, static_edge_index)
        loss = loss_fn(y_hat, labels)
        total_loss.append(loss.item())
print(f"Test MSE: {sum(total_loss) / len(total_loss):.4f}")


# --- code cell ---

# Install PyTorch 1.6.0 with CUDA 10.2
# !pip install torch==1.6.0  # Jupyter-only

# Install the required PyTorch Geometric dependencies
# !pip install torch-spline-conv==latest+cu102 torch-scatter==latest+cu102 torch-cluster==latest+cu102 torch-sparse==latest+cu102 -f https://pytorch-geometric.com/whl/torch-1.6.0.html  # Jupyter-only

# Install the custom PyTorch Geometric Temporal version
# !pip install git+https://github.com/elmahyai/pytorch_geometric_temporal  # Jupyter-only
