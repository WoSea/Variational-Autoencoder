import torch
from torch import nn
import torch.nn.functional as F


class TextAutoencoder(nn.Module):
    """
    Reconstruction Autoencoder for text:
    input sequence -> encode -> decode sequence
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, teacher_forcing_inputs):
        # x: (B, T) use for encoder
        # teacher_forcing_inputs: (B, T) input for decoder (shifted)
        emb_enc = self.embedding(x)
        _, (h, c) = self.encoder(emb_enc)
        emb_dec = self.embedding(teacher_forcing_inputs)
        dec_out, _ = self.decoder(emb_dec, (h, c))
        logits = self.output_layer(dec_out)
        return logits


class TextVAE(nn.Module):
    """
    VAE for text - "sequence representation + reconstruction"
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x):
        emb = self.embedding(x)
        _, (h, c) = self.encoder(emb)   # h: (1, B, H)
        h = h.squeeze(0)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, decoder_inputs):
        # z: (B, latent_dim)
        h0 = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)  # (1, B, H)
        c0 = torch.zeros_like(h0)
        emb_dec = self.embedding(decoder_inputs)
        dec_out, _ = self.decoder(emb_dec, (h0, c0))
        logits = self.output_layer(dec_out)
        return logits

    def forward(self, x, decoder_inputs):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, decoder_inputs)
        return logits, mu, logvar


def text_vae_loss(logits, targets, mu, logvar):
    # reconstruction: cross entropy
    ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0
    )
    # KL
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return ce + kl


class Seq2SeqVAE(nn.Module):
    """
    Seq2Seq VAE: encoder input -> latent -> decoder output (summary / paraphrase)
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, latent_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # Encoder
        self.encoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

    def encode(self, src):
        emb = self.embedding(src)
        _, (h, c) = self.encoder(emb)
        h = h.squeeze(0)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, tgt_inputs):
        h0 = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        emb = self.embedding(tgt_inputs)
        out, _ = self.decoder(emb, (h0, c0))
        logits = self.output_layer(out)
        return logits

    def forward(self, src, tgt_inputs):
        mu, logvar = self.encode(src)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, tgt_inputs)
        return logits, mu, logvar


def seq2seq_vae_loss(logits, targets, mu, logvar):
    ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0
    )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return ce + kl
