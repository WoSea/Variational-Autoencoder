import torch
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F

# Conv-VAE Architecture
class ConvVAE(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),  # 28x28 -> 14x14
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 14x14 -> 7x7
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc_mu = nn.Linear(64*7*7, latent_dim)
        self.fc_logvar = nn.Linear(64*7*7, latent_dim)

        # Decoder
        self.fc_decode = nn.Linear(latent_dim, 64*7*7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        x_hat = self.fc_decode(z).view(-1, 64, 7, 7)
        x_hat = self.decoder(x_hat)
        return x_hat, mu, logvar

#  Loss function
def vae_loss(x_hat, x, mu, logvar):
    recon = F.binary_cross_entropy(x_hat, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl

# Training loop
def train_vae_image():
    transform = transforms.Compose([transforms.ToTensor()])
    data = datasets.MNIST('data/', train=True, transform=transform, download=True)
    loader = DataLoader(data, batch_size=128, shuffle=True)

    model = ConvVAE(latent_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        for x, _ in loader:
            x_hat, mu, logvar = model(x)
            loss = vae_loss(x_hat, x, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"Epoch {epoch+1}, Loss = {loss.item():.2f}")
    return model

if __name__ == "__main__":
    vae = train_vae_image()
