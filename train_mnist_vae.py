import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.conv_vae_mnist import ConvVAE, vae_loss


def train(device="cpu", epochs=5, batch_size=128, latent_dim=16):
    transform = transforms.Compose([transforms.ToTensor()])

    train_data = datasets.MNIST(
        root="data", train=True, transform=transform, download=True
    )
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    model = ConvVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0
        for x, _ in tqdm(loader, desc=f"Epoch {epoch}"):
            x = x.to(device)
            x_hat, mu, logvar = model(x)
            loss = vae_loss(x_hat, x, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}, loss = {total_loss / len(loader):.2f}")

    torch.save(model.state_dict(), "mnist_vae.pth")
    print("Saved model mnist_vae.pth")
    return model


def sample_images(model, device="cpu", n=16, latent_dim=16, filename="samples.png"):
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, latent_dim).to(device)
        x_hat = model.decode(z).cpu()

    grid_size = int(n ** 0.5)
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(4, 4))
    idx = 0
    for i in range(grid_size):
        for j in range(grid_size):
            axes[i, j].imshow(x_hat[idx, 0].numpy(), cmap="gray")
            axes[i, j].axis("off")
            idx += 1

    plt.tight_layout()
    plt.savefig(filename)
    print(f"Image saved: {filename}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = train(device=device, epochs=5)
    sample_images(model, device=device, latent_dim=model.latent_dim)