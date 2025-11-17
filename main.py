from vae_image import train_vae_image
from vae_text import TextVAE

# Training VAE for images
vae_img = train_vae_image()

# Initializing VAE for text
vae_text = TextVAE(vocab_size=5000)
print("Initializing VAE for text with vocab size 5000")
