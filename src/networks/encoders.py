import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPEncoder(nn.Module):
    """MLP state encoder with LayerNorm."""

    def __init__(self, obs_dim: int, embed_dim: int, hidden_dims=(256,)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ELU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, embed_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)


class CNNEncoder(nn.Module):
    """CNN encoder for pixel observations (Nature DQN architecture)."""

    def __init__(self, obs_channels: int = 3, embed_dim: int = 512, image_size: int = 84):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(obs_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, obs_channels, image_size, image_size)
            flat_size = self.conv(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat_size, embed_dim), nn.ReLU())

    def forward(self, obs):
        obs = obs.float() / 255.0
        return self.fc(self.conv(obs).flatten(1))


class ProprioceptiveEncoder(nn.Module):
    """Encoder for proprioceptive observations (joint angles, velocities, IMU)."""

    def __init__(self, obs_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, obs):
        return self.net(obs)


class AttentionEncoder(nn.Module):
    """Transformer encoder for multi-entity observations."""

    def __init__(self, entity_dim: int, embed_dim: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(entity_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward=embed_dim * 4,
                                                    batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, entities: torch.Tensor):
        # entities: (B, N, entity_dim)
        x = self.input_proj(entities)
        x = self.transformer(x)
        return self.pool(x.transpose(1, 2)).squeeze(-1)
