import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.text_models import TextVAE, text_vae_loss
from sentence_utils import build_vocab, SentenceDataset

# Reconstruction Text VAE
def main(device="cpu", epochs=20, batch_size=8):
    sentences = [
        "Artificial intelligence is the simulation of human intelligence",
        "Deep learning uses neural networks with many layers",
        "Variational autoencoders learn latent representations",
        "Generative models can synthesize realistic data",
        "Sequence models are useful for language tasks",
    ]

    stoi, itos = build_vocab(sentences)
    vocab_size = len(itos)

    dataset = SentenceDataset(sentences, stoi, max_len=16, mode="ae")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TextVAE(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0
        for x, dec_in, targets in tqdm(loader, desc=f"Epoch {epoch}"):
            x, dec_in, targets = x.to(device), dec_in.to(device), targets.to(device)
            logits, mu, logvar = model(x, dec_in)
            loss = text_vae_loss(logits, targets, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}, loss = {total_loss / len(loader):.4f}")

    torch.save(
        {"model_state": model.state_dict(), "stoi": stoi, "itos": itos},
        "text_vae.pth",
    )
    print("Saved text_vae.pth model")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    main(device=device)
