import torch
from torch import nn

# Sequence VAE (LSTM-VAE)
class TextVAE(nn.Module):
    def __init__(self, vocab_size, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.encoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder_lstm = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        emb = self.embed(x)
        _, (h, _) = self.encoder(emb)
        h = h.squeeze(0)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        z_expanded = z.unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder_lstm(z_expanded)
        logits = self.output_layer(dec_out)
        return logits, mu, logvar

# cross-entropy + KL divergence loss (Kullback–Leibler divergence)
def text_vae_loss(logits, targets, mu, logvar):
    ce = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return ce + kl
