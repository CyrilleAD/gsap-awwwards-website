"""Module des modèles GAN pour le projet IA Générative."""

from .base_gan import Generator, Discriminator, BaseGAN
from .dcgan import DCGANGenerator, DCGANDiscriminator, DCGAN
from .cyclegan import CycleGANGenerator, CycleGANDiscriminator, CycleGAN
from .utils import weights_init, save_model, load_model
from .losses import GANLoss, CycleLoss, IdentityLoss

__all__ = [
    "Generator",
    "Discriminator",
    "BaseGAN",
    "DCGANGenerator",
    "DCGANDiscriminator",
    "DCGAN",
    "CycleGANGenerator",
    "CycleGANDiscriminator",
    "CycleGAN",
    "weights_init",
    "save_model",
    "load_model",
    "GANLoss",
    "CycleLoss",
    "IdentityLoss"
]