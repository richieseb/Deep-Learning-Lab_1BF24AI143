# 1. Plain Multilayer Perceptron (with optional Dropout)
class PlainMLP(nn.Module):
    def __init__(self, in_features=784, hidden_dim=256, num_classes=10, dropout_p=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# 2. Residual Block for MLPs
class ResidualMLPBlock(nn.Module):
    def __init__(self, dim, dropout_p=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x)) # Skip connection

# 3. Deep Residual MLP
class ResMLP(nn.Module):
    def __init__(self, in_features=784, hidden_dim=256, num_blocks=3, num_classes=10, dropout_p=0.0):
        super().__init__()
        self.flatten = nn.Flatten()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim, dropout_p) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)
