"""Fonctions de perte pour les modèles GAN."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from loguru import logger


class GANLoss(nn.Module):
    """Fonction de perte standard pour GAN."""
    
    def __init__(self, loss_type: str = 'bce', target_real_label: float = 1.0, target_fake_label: float = 0.0):
        """
        Args:
            loss_type: Type de perte ('bce', 'mse', 'wgan', 'lsgan')
            target_real_label: Label pour les vraies images
            target_fake_label: Label pour les fausses images
        """
        super(GANLoss, self).__init__()
        
        self.loss_type = loss_type.lower()
        self.target_real_label = target_real_label
        self.target_fake_label = target_fake_label
        
        # Définir la fonction de perte
        if self.loss_type == 'bce':
            self.loss_fn = nn.BCELoss()
        elif self.loss_type == 'mse' or self.loss_type == 'lsgan':
            self.loss_fn = nn.MSELoss()
        elif self.loss_type == 'wgan':
            self.loss_fn = None  # WGAN utilise une perte personnalisée
        else:
            raise ValueError(f"Type de perte non supporté: {loss_type}")
        
        logger.info(f"GANLoss initialisé avec {self.loss_type}")
    
    def get_target_tensor(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """Crée un tensor de labels cibles."""
        target_label = self.target_real_label if target_is_real else self.target_fake_label
        return torch.full_like(prediction, target_label, device=prediction.device)
    
    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        """Calcule la perte GAN."""
        if self.loss_type == 'wgan':
            # WGAN: maximiser D(x) - D(G(z))
            if target_is_real:
                return -prediction.mean()
            else:
                return prediction.mean()
        else:
            # BCE, MSE, LSGAN
            target_tensor = self.get_target_tensor(prediction, target_is_real)
            return self.loss_fn(prediction, target_tensor)


class WGANGPLoss(nn.Module):
    """Fonction de perte WGAN avec Gradient Penalty."""
    
    def __init__(self, lambda_gp: float = 10.0):
        super(WGANGPLoss, self).__init__()
        self.lambda_gp = lambda_gp
    
    def compute_gradient_penalty(self, discriminator: nn.Module, 
                               real_samples: torch.Tensor, 
                               fake_samples: torch.Tensor) -> torch.Tensor:
        """Calcule la pénalité de gradient."""
        batch_size = real_samples.size(0)
        device = real_samples.device
        
        # Générer des coefficients d'interpolation aléatoires
        alpha = torch.rand(batch_size, 1, 1, 1, device=device)
        alpha = alpha.expand_as(real_samples)
        
        # Interpoler entre vraies et fausses images
        interpolated = alpha * real_samples + (1 - alpha) * fake_samples
        interpolated.requires_grad_(True)
        
        # Calculer les prédictions du discriminateur
        disc_interpolated = discriminator(interpolated)
        
        # Calculer les gradients
        gradients = torch.autograd.grad(
            outputs=disc_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(disc_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Calculer la norme des gradients
        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        
        # Pénalité de gradient
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        
        return gradient_penalty
    
    def discriminator_loss(self, discriminator: nn.Module,
                          real_samples: torch.Tensor,
                          fake_samples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Calcule la perte du discriminateur WGAN-GP."""
        # Prédictions
        real_pred = discriminator(real_samples)
        fake_pred = discriminator(fake_samples.detach())
        
        # Perte WGAN
        wgan_loss = fake_pred.mean() - real_pred.mean()
        
        # Pénalité de gradient
        gradient_penalty = self.compute_gradient_penalty(discriminator, real_samples, fake_samples)
        
        # Perte totale
        total_loss = wgan_loss + self.lambda_gp * gradient_penalty
        
        return total_loss, gradient_penalty
    
    def generator_loss(self, discriminator: nn.Module, fake_samples: torch.Tensor) -> torch.Tensor:
        """Calcule la perte du générateur WGAN-GP."""
        fake_pred = discriminator(fake_samples)
        return -fake_pred.mean()


class LSGANLoss(nn.Module):
    """Fonction de perte Least Squares GAN."""
    
    def __init__(self, target_real_label: float = 1.0, target_fake_label: float = 0.0):
        super(LSGANLoss, self).__init__()
        self.target_real_label = target_real_label
        self.target_fake_label = target_fake_label
        self.loss_fn = nn.MSELoss()
    
    def discriminator_loss(self, real_pred: torch.Tensor, fake_pred: torch.Tensor) -> torch.Tensor:
        """Calcule la perte du discriminateur LSGAN."""
        real_target = torch.full_like(real_pred, self.target_real_label)
        fake_target = torch.full_like(fake_pred, self.target_fake_label)
        
        real_loss = self.loss_fn(real_pred, real_target)
        fake_loss = self.loss_fn(fake_pred, fake_target)
        
        return (real_loss + fake_loss) * 0.5
    
    def generator_loss(self, fake_pred: torch.Tensor) -> torch.Tensor:
        """Calcule la perte du générateur LSGAN."""
        target = torch.full_like(fake_pred, self.target_real_label)
        return self.loss_fn(fake_pred, target)


class CycleLoss(nn.Module):
    """Fonction de perte de cycle pour CycleGAN."""
    
    def __init__(self, lambda_cycle: float = 10.0):
        super(CycleLoss, self).__init__()
        self.lambda_cycle = lambda_cycle
        self.loss_fn = nn.L1Loss()
    
    def forward(self, real_images: torch.Tensor, reconstructed_images: torch.Tensor) -> torch.Tensor:
        """Calcule la perte de cycle."""
        return self.lambda_cycle * self.loss_fn(reconstructed_images, real_images)


class IdentityLoss(nn.Module):
    """Fonction de perte d'identité pour CycleGAN."""
    
    def __init__(self, lambda_identity: float = 5.0):
        super(IdentityLoss, self).__init__()
        self.lambda_identity = lambda_identity
        self.loss_fn = nn.L1Loss()
    
    def forward(self, real_images: torch.Tensor, identity_images: torch.Tensor) -> torch.Tensor:
        """Calcule la perte d'identité."""
        return self.lambda_identity * self.loss_fn(identity_images, real_images)


class PerceptualLoss(nn.Module):
    """Fonction de perte perceptuelle utilisant un réseau pré-entraîné."""
    
    def __init__(self, feature_extractor: nn.Module = None, layers: list = None, weights: list = None):
        super(PerceptualLoss, self).__init__()
        
        if feature_extractor is None:
            # Utiliser VGG16 par défaut
            import torchvision.models as models
            vgg = models.vgg16(pretrained=True).features
            self.feature_extractor = vgg.eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        else:
            self.feature_extractor = feature_extractor
        
        self.layers = layers or [3, 8, 15, 22]  # Couches VGG16
        self.weights = weights or [1.0, 1.0, 1.0, 1.0]
        self.loss_fn = nn.MSELoss()
    
    def extract_features(self, x: torch.Tensor) -> list:
        """Extrait les features de différentes couches."""
        features = []
        for i, layer in enumerate(self.feature_extractor):
            x = layer(x)
            if i in self.layers:
                features.append(x)
        return features
    
    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calcule la perte perceptuelle."""
        # Normaliser les images pour VGG
        mean = torch.tensor([0.485, 0.456, 0.406], device=generated.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=generated.device).view(1, 3, 1, 1)
        
        generated_norm = (generated - mean) / std
        target_norm = (target - mean) / std
        
        # Extraire les features
        gen_features = self.extract_features(generated_norm)
        target_features = self.extract_features(target_norm)
        
        # Calculer la perte
        total_loss = 0
        for gen_feat, target_feat, weight in zip(gen_features, target_features, self.weights):
            total_loss += weight * self.loss_fn(gen_feat, target_feat)
        
        return total_loss


class StyleLoss(nn.Module):
    """Fonction de perte de style basée sur les matrices de Gram."""
    
    def __init__(self, feature_extractor: nn.Module = None):
        super(StyleLoss, self).__init__()
        
        if feature_extractor is None:
            import torchvision.models as models
            vgg = models.vgg16(pretrained=True).features
            self.feature_extractor = vgg.eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
        else:
            self.feature_extractor = feature_extractor
        
        self.loss_fn = nn.MSELoss()
    
    def gram_matrix(self, features: torch.Tensor) -> torch.Tensor:
        """Calcule la matrice de Gram."""
        batch_size, channels, height, width = features.size()
        features = features.view(batch_size, channels, height * width)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (channels * height * width)
    
    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Calcule la perte de style."""
        # Extraire les features
        gen_features = self.feature_extractor(generated)
        target_features = self.feature_extractor(target)
        
        # Calculer les matrices de Gram
        gen_gram = self.gram_matrix(gen_features)
        target_gram = self.gram_matrix(target_features)
        
        # Calculer la perte
        return self.loss_fn(gen_gram, target_gram)


class AdversarialLoss(nn.Module):
    """Fonction de perte adversariale configurable."""
    
    def __init__(self, loss_type: str = 'bce', lambda_adv: float = 1.0):
        super(AdversarialLoss, self).__init__()
        self.lambda_adv = lambda_adv
        
        if loss_type == 'bce':
            self.gan_loss = GANLoss('bce')
        elif loss_type == 'lsgan':
            self.gan_loss = LSGANLoss()
        elif loss_type == 'wgan-gp':
            self.gan_loss = WGANGPLoss()
        else:
            raise ValueError(f"Type de perte adversariale non supporté: {loss_type}")
    
    def discriminator_loss(self, *args, **kwargs) -> torch.Tensor:
        """Calcule la perte du discriminateur."""
        if hasattr(self.gan_loss, 'discriminator_loss'):
            loss, *extras = self.gan_loss.discriminator_loss(*args, **kwargs)
            return self.lambda_adv * loss, *extras
        else:
            # Pour GANLoss standard
            real_pred, fake_pred = args[:2]
            real_loss = self.gan_loss(real_pred, True)
            fake_loss = self.gan_loss(fake_pred, False)
            return self.lambda_adv * (real_loss + fake_loss) * 0.5
    
    def generator_loss(self, *args, **kwargs) -> torch.Tensor:
        """Calcule la perte du générateur."""
        if hasattr(self.gan_loss, 'generator_loss'):
            return self.lambda_adv * self.gan_loss.generator_loss(*args, **kwargs)
        else:
            # Pour GANLoss standard
            fake_pred = args[0]
            return self.lambda_adv * self.gan_loss(fake_pred, True)


class CombinedLoss(nn.Module):
    """Combine plusieurs fonctions de perte."""
    
    def __init__(self, losses: dict):
        """
        Args:
            losses: Dictionnaire {nom: (fonction_perte, poids)}
        """
        super(CombinedLoss, self).__init__()
        self.losses = nn.ModuleDict()
        self.weights = {}
        
        for name, (loss_fn, weight) in losses.items():
            self.losses[name] = loss_fn
            self.weights[name] = weight
    
    def forward(self, **kwargs) -> Tuple[torch.Tensor, dict]:
        """Calcule la perte combinée."""
        total_loss = 0
        loss_dict = {}
        
        for name, loss_fn in self.losses.items():
            if name in kwargs:
                loss_value = loss_fn(**kwargs[name])
                weighted_loss = self.weights[name] * loss_value
                total_loss += weighted_loss
                loss_dict[name] = loss_value.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    # Test des fonctions de perte
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test GANLoss
    gan_loss = GANLoss('bce')
    fake_pred = torch.rand(4, 1, device=device)
    loss = gan_loss(fake_pred, True)
    print(f"GANLoss: {loss.item()}")
    
    # Test WGANGPLoss
    wgan_loss = WGANGPLoss()
    real_samples = torch.rand(4, 3, 64, 64, device=device)
    fake_samples = torch.rand(4, 3, 64, 64, device=device)
    
    # Créer un discriminateur simple pour le test
    discriminator = nn.Sequential(
        nn.Conv2d(3, 64, 4, 2, 1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(64, 1, 4, 2, 1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten()
    ).to(device)
    
    disc_loss, gp = wgan_loss.discriminator_loss(discriminator, real_samples, fake_samples)
    print(f"WGAN-GP Discriminator Loss: {disc_loss.item()}, GP: {gp.item()}")
    
    # Test CycleLoss
    cycle_loss = CycleLoss()
    reconstructed = torch.rand(4, 3, 64, 64, device=device)
    cycle_loss_value = cycle_loss(real_samples, reconstructed)
    print(f"Cycle Loss: {cycle_loss_value.item()}")
    
    logger.info("Tests des fonctions de perte terminés")