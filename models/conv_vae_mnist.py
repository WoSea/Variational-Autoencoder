import torch
from torch import nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 1x28x28 -> 64x7x7
        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # 14x14 --> 32×14×14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 7x7 --> 64×7×7
            nn.ReLU(),
        )
        self.enc_fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.enc_fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

        # Decoder: latent -> 64x7x7 -> 1x28x28
        self.dec_fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder_cnn(x)          # (B, 64, 7, 7)
        h = h.view(x.size(0), -1)
        mu = self.enc_fc_mu(h)
        logvar = self.enc_fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.dec_fc(z)
        h = h.view(z.size(0), 64, 7, 7)
        x_hat = self.decoder_cnn(h)
        return x_hat

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def vae_loss(x_hat, x, mu, logvar):
    # Reconstruction loss: BCE
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum")
    # KL divergence
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl
