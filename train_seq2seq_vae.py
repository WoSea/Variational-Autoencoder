import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.text_models import Seq2SeqVAE, seq2seq_vae_loss
from sentence_utils import simple_tokenize, build_vocab, SentenceDataset

# Seq2Seq VAE summary / rewriting
def main(device="cpu", epochs=30, batch_size=4):
    # Toy dataset: (source, target) – target shorter summary/paraphrase of source
    pairs = [
        (
            "Artificial intelligence is the simulation of human intelligence processes by machines",
            "Artificial intelligence simulates human intelligence",
        ),
        (
            "Deep learning uses neural networks with many layers to learn representations",
            "Deep learning uses deep neural networks",
        ),
        (
            "Variational autoencoders learn a latent distribution of data",
            "VAEs learn latent distributions",
        ),
        (
            "Diffusion models generate data by gradually denoising random noise",
            "Diffusion models denoise noise to generate data",
        ),
    ]

    all_sentences = [s for p in pairs for s in p]
    stoi, itos = build_vocab(all_sentences)
    vocab_size = len(itos)

    dataset = SentenceDataset(pairs, stoi, max_len=20, mode="pair")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = Seq2SeqVAE(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    for epoch in range(1, epochs + 1):
        total_loss = 0
        for src, tgt_in, tgt in tqdm(loader, desc=f"Epoch {epoch}"):
            src, tgt_in, tgt = src.to(device), tgt_in.to(device), tgt.to(device)
            logits, mu, logvar = model(src, tgt_in)
            loss = seq2seq_vae_loss(logits, tgt, mu, logvar)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}, loss = {total_loss / len(loader):.4f}")

    torch.save(
        {"model_state": model.state_dict(), "stoi": stoi, "itos": itos},
        "seq2seq_vae.pth",
    )
    print("Saved seq2seq_vae.pth model")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    main(device=device)
