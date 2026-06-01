# Description: Short example for Time Series Forecasting with PyG Temporal in Python.

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import Linear

try:
    from torch_geometric_temporal.nn.recurrent import GConvLSTM
    from torch_geometric_temporal.signal import DynamicGraphTemporalSignal

    _HAS_PYG = True
except ImportError:
    GConvLSTM = None
    DynamicGraphTemporalSignal = None
    _HAS_PYG = False

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


class TemporalGNN(torch.nn.Module):
    """Temporal Graph Neural Network for time series forecasting."""

    def __init__(self, node_features, hidden_features, output_features):
        super().__init__()
        self.recurrent = GConvLSTM(node_features, hidden_features, 1)
        self.linear = Linear(hidden_features, output_features)

    def forward(self, x, edge_index, edge_weight, h):
        """Forward pass through the temporal GNN."""
        h = self.recurrent(x, edge_index, edge_weight, h)
        return self.linear(h), h


def generate_temporal_graph_data(n_nodes=5, n_timesteps=50, seed=42):
    if not _HAS_PYG:
        raise ImportError("torch_geometric_temporal is required for graph training")
    """Generate synthetic temporal graph data."""
    np.random.seed(seed)
    # Create static edge structure (fully connected graph)
    edges = np.array(
        [[i, j] for i in range(n_nodes) for j in range(n_nodes) if i != j]
    ).T
    # Generate time-varying node features
    features = []
    for t in range(n_timesteps):
        # Create correlated features with some temporal structure
        base = np.sin(2 * np.pi * t / 10)  # Periodic pattern
        noise = np.random.normal(0, 0.1, (n_nodes, 1))
        feature = base + noise
        features.append(feature)

    # Generate edge weights (can vary over time)
    edge_weights = [
        np.random.rand(edges.shape[1]) * 0.5 + 0.5 for _ in range(n_timesteps)
    ]
    # Targets: sum of node features (aggregated sensor reading)
    targets = [torch.tensor(f.sum(axis=0), dtype=torch.float) for f in features]
    # Create dynamic graph signal
    data = DynamicGraphTemporalSignal(
        edge_indices=[
            torch.tensor(edges, dtype=torch.long) for _ in range(n_timesteps)
        ],
        edge_weights=[torch.tensor(w, dtype=torch.float) for w in edge_weights],
        features=[torch.tensor(f, dtype=torch.float) for f in features],
        targets=targets,
    )
    return data


def train_model(model, data, epochs=100, lr=0.01):
    """Train the temporal GNN model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    losses = []
    for epoch in range(epochs):
        h = None  # Initial hidden state
        total_loss = 0
        for time, snapshot in enumerate(data):
            x = snapshot.x
            edge_index = snapshot.edge_index
            edge_weight = snapshot.edge_weight
            target = snapshot.y
            # Forward pass
            output, h = model(x, edge_index, edge_weight, h)
            loss = criterion(output, target)
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        losses.append(total_loss)
        if (epoch + 1) % 20 == 0:
            logger.info(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss:.4f}")

    return losses


def evaluate_model(model, data):
    """Evaluate the model on test data."""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        h = None
        for snapshot in data:
            x = snapshot.x
            edge_index = snapshot.edge_index
            edge_weight = snapshot.edge_weight
            target = snapshot.y
            output, h = model(x, edge_index, edge_weight, h)
            predictions.append(output.numpy())
            targets.append(target.numpy())

    return np.array(predictions), np.array(targets)


def _fallback_linear_demo() -> None:
    rng = np.random.default_rng(42)
    x = torch.linspace(0, 4 * np.pi, 50).unsqueeze(1)
    y = torch.sin(x) + 0.1 * torch.randn_like(x)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    logger.info("PyG Temporal unavailable; ran 1D linear fallback (final loss=%.4f)", float(loss))


def main(plot: bool = False):
    np.random.seed(42)
    """Run complete example."""
    if not _HAS_PYG:
        _fallback_linear_demo()
        return
    logger.info("PyG Temporal: Time Series Forecasting Example")
    # Generate data
    logger.info("\n1. Generating temporal graph data...")
    train_data = generate_temporal_graph_data(n_nodes=5, n_timesteps=50)
    test_data = generate_temporal_graph_data(n_nodes=5, n_timesteps=30, seed=42)
    logger.info(f"   Training timesteps: {len(train_data)}")
    logger.info(f"   Test timesteps: {len(test_data)}")
    # Initialize model
    logger.info("\n2. Initializing model...")
    model = TemporalGNN(node_features=1, hidden_features=16, output_features=1)
    logger.info(f"   Model parameters: {sum(p.numel() for p in model.parameters())}")
    # Train model
    logger.info("\n3. Training model...")
    losses = train_model(model, train_data, epochs=10, lr=0.01)
    # Evaluate model
    logger.info("\n4. Evaluating model...")
    predictions, targets = evaluate_model(model, test_data)
    # Calculate metrics
    mse = np.mean((predictions.flatten() - targets.flatten()) ** 2)
    mae = np.mean(np.abs(predictions.flatten() - targets.flatten()))
    logger.info(f"   Test MSE: {mse:.4f}")
    logger.info(f"   Test MAE: {mae:.4f}")
    # Visualizations
    logger.info("\n5. Creating visualizations...")
    if plot:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        # Plot training loss
        axes[0].plot(losses, linewidth=2)
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        # Plot predictions vs targets
        timesteps = np.arange(len(targets))
        axes[1].plot(
            timesteps,
            targets.flatten(),
            "o-",
            label="Ground Truth",
            linewidth=2,
            alpha=0.7,
        )
        axes[1].plot(
            timesteps,
            predictions.flatten(),
            "s-",
            label="Predictions",
            linewidth=2,
            alpha=0.7,
            linestyle="--",
        )
        axes[1].set_title("Predictions vs Ground Truth (Test Set)")
        axes[1].set_xlabel("Timestep")
        axes[1].set_ylabel("Aggregated Sensor Reading")
        axes[1].legend()
        plt.tight_layout()
        plt.savefig("pyg_temporal_forecasting.png", dpi=300)
        plt.close()
    logger.info("   Saved visualization to 'pyg_temporal_forecasting.png'")
    logger.info("=== Example completed successfully! ===")


if __name__ == "__main__":
    main()
