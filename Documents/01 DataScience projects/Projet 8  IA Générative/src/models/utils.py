"""Utilitaires pour les modèles GAN."""

import torch
import torch.nn as nn
import os
from typing import Dict, Any, Optional, Tuple
import json
from pathlib import Path
from loguru import logger
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from datetime import datetime


def weights_init(m):
    """Initialise les poids des couches de convolution et de normalisation."""
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
    elif classname.find('InstanceNorm') != -1:
        if m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


def xavier_init(m):
    """Initialisation Xavier pour les poids."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if m.weight is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def kaiming_init(m):
    """Initialisation Kaiming pour les poids."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if m.weight is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def save_model(model: nn.Module, 
               filepath: str, 
               epoch: int = 0, 
               optimizer_state: Optional[Dict] = None,
               scheduler_state: Optional[Dict] = None,
               loss: Optional[float] = None,
               metrics: Optional[Dict] = None,
               config: Optional[Dict] = None) -> None:
    """Sauvegarde un modèle avec ses métadonnées."""
    
    # Créer le répertoire si nécessaire
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Préparer le checkpoint
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'timestamp': datetime.now().isoformat(),
        'model_class': model.__class__.__name__
    }
    
    # Ajouter les états optionnels
    if optimizer_state is not None:
        checkpoint['optimizer_state_dict'] = optimizer_state
    
    if scheduler_state is not None:
        checkpoint['scheduler_state_dict'] = scheduler_state
    
    if loss is not None:
        checkpoint['loss'] = loss
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    if config is not None:
        checkpoint['config'] = config
    
    # Sauvegarder
    torch.save(checkpoint, filepath)
    logger.info(f"Modèle sauvegardé: {filepath}")


def load_model(model: nn.Module, 
               filepath: str, 
               device: str = 'cpu',
               strict: bool = True) -> Tuple[int, Optional[Dict], Optional[Dict], Optional[float], Optional[Dict]]:
    """Charge un modèle et ses métadonnées."""
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier de modèle non trouvé: {filepath}")
    
    # Charger le checkpoint
    checkpoint = torch.load(filepath, map_location=device)
    
    # Charger les poids du modèle
    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    
    # Extraire les métadonnées
    epoch = checkpoint.get('epoch', 0)
    optimizer_state = checkpoint.get('optimizer_state_dict', None)
    scheduler_state = checkpoint.get('scheduler_state_dict', None)
    loss = checkpoint.get('loss', None)
    metrics = checkpoint.get('metrics', None)
    
    logger.info(f"Modèle chargé: {filepath}, époque {epoch}")
    
    return epoch, optimizer_state, scheduler_state, loss, metrics


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Compte les paramètres d'un modèle."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }


def get_model_size(model: nn.Module) -> Dict[str, float]:
    """Calcule la taille du modèle en mémoire."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return {
        'parameters_size_mb': param_size / 1024 / 1024,
        'buffers_size_mb': buffer_size / 1024 / 1024,
        'total_size_mb': size_mb
    }


def tensor_to_image(tensor: torch.Tensor, normalize: bool = True) -> np.ndarray:
    """Convertit un tensor en image numpy."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    if tensor.dim() == 3:
        tensor = tensor.permute(1, 2, 0)
    
    # Dénormaliser si nécessaire
    if normalize:
        tensor = tensor * 0.5 + 0.5  # De [-1, 1] à [0, 1]
    
    # Convertir en numpy et clipper
    image = tensor.detach().cpu().numpy()
    image = np.clip(image, 0, 1)
    
    return image


def save_image_grid(images: torch.Tensor, 
                   filepath: str, 
                   nrow: int = 8, 
                   normalize: bool = True,
                   title: Optional[str] = None) -> None:
    """Sauvegarde une grille d'images."""
    import torchvision.utils as vutils
    
    # Créer le répertoire si nécessaire
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Normaliser si nécessaire
    if normalize:
        images = images * 0.5 + 0.5
    
    # Créer la grille
    grid = vutils.make_grid(images, nrow=nrow, padding=2, normalize=False)
    
    # Convertir en PIL Image
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_np = (grid_np * 255).astype(np.uint8)
    
    # Sauvegarder
    pil_image = Image.fromarray(grid_np)
    pil_image.save(filepath)
    
    logger.info(f"Grille d'images sauvegardée: {filepath}")


def create_comparison_grid(real_images: torch.Tensor,
                          fake_images: torch.Tensor,
                          filepath: str,
                          titles: Optional[list] = None) -> None:
    """Crée une grille de comparaison entre vraies et fausses images."""
    batch_size = min(real_images.size(0), fake_images.size(0), 8)
    
    fig, axes = plt.subplots(2, batch_size, figsize=(batch_size * 2, 4))
    
    if titles is None:
        titles = ['Real', 'Generated']
    
    for i in range(batch_size):
        # Images réelles
        real_img = tensor_to_image(real_images[i])
        axes[0, i].imshow(real_img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title(titles[0])
        
        # Images générées
        fake_img = tensor_to_image(fake_images[i])
        axes[1, i].imshow(fake_img)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title(titles[1])
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Grille de comparaison sauvegardée: {filepath}")


def interpolate_latent(model: nn.Module,
                      z1: torch.Tensor,
                      z2: torch.Tensor,
                      steps: int = 10) -> torch.Tensor:
    """Interpole entre deux vecteurs latents."""
    alphas = torch.linspace(0, 1, steps, device=z1.device)
    interpolated_images = []
    
    with torch.no_grad():
        for alpha in alphas:
            z_interp = alpha * z2 + (1 - alpha) * z1
            img = model(z_interp)
            interpolated_images.append(img)
    
    return torch.cat(interpolated_images, dim=0)


def calculate_gradient_penalty(discriminator: nn.Module,
                             real_samples: torch.Tensor,
                             fake_samples: torch.Tensor,
                             device: str) -> torch.Tensor:
    """Calcule la pénalité de gradient pour WGAN-GP."""
    batch_size = real_samples.size(0)
    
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


def spectral_normalization(module: nn.Module) -> nn.Module:
    """Applique la normalisation spectrale à un module."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        return nn.utils.spectral_norm(module)
    return module


def apply_spectral_norm(model: nn.Module) -> nn.Module:
    """Applique la normalisation spectrale à toutes les couches appropriées."""
    for name, module in model.named_children():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            setattr(model, name, nn.utils.spectral_norm(module))
        else:
            apply_spectral_norm(module)
    return model


def freeze_model(model: nn.Module) -> None:
    """Gèle tous les paramètres d'un modèle."""
    for param in model.parameters():
        param.requires_grad = False
    logger.info(f"Modèle {model.__class__.__name__} gelé")


def unfreeze_model(model: nn.Module) -> None:
    """Dégèle tous les paramètres d'un modèle."""
    for param in model.parameters():
        param.requires_grad = True
    logger.info(f"Modèle {model.__class__.__name__} dégelé")


def get_device_info() -> Dict[str, Any]:
    """Retourne les informations sur le device disponible."""
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None
    }
    
    if torch.cuda.is_available():
        info['device_name'] = torch.cuda.get_device_name()
        info['memory_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
        info['memory_reserved'] = torch.cuda.memory_reserved() / 1024**3  # GB
    
    return info


def clear_gpu_memory() -> None:
    """Nettoie la mémoire GPU."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("Mémoire GPU nettoyée")


def set_seed(seed: int = 42) -> None:
    """Définit la graine pour la reproductibilité."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Graine définie à {seed}")


def save_model_config(config: Dict[str, Any], filepath: str) -> None:
    """Sauvegarde la configuration d'un modèle."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"Configuration sauvegardée: {filepath}")


def load_model_config(filepath: str) -> Dict[str, Any]:
    """Charge la configuration d'un modèle."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Fichier de configuration non trouvé: {filepath}")
    
    with open(filepath, 'r') as f:
        config = json.load(f)
    
    logger.info(f"Configuration chargée: {filepath}")
    return config


def create_model_summary(model: nn.Module, input_size: tuple) -> str:
    """Crée un résumé détaillé du modèle."""
    try:
        from torchsummary import summary
        import io
        import sys
        
        # Capturer la sortie de summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        summary(model, input_size)
        
        sys.stdout = old_stdout
        summary_str = buffer.getvalue()
        
        return summary_str
    except ImportError:
        logger.warning("torchsummary non disponible, utilisation d'un résumé basique")
        
        # Résumé basique
        param_info = count_parameters(model)
        size_info = get_model_size(model)
        
        summary_str = f"""
Modèle: {model.__class__.__name__}
Paramètres totaux: {param_info['total_parameters']:,}
Paramètres entraînables: {param_info['trainable_parameters']:,}
Taille du modèle: {size_info['total_size_mb']:.2f} MB
"""
        return summary_str


class ModelCheckpoint:
    """Gestionnaire de checkpoints pour les modèles."""
    
    def __init__(self, 
                 checkpoint_dir: str,
                 model_name: str,
                 save_best: bool = True,
                 save_last: bool = True,
                 monitor: str = 'loss',
                 mode: str = 'min'):
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_name = model_name
        self.save_best = save_best
        self.save_last = save_last
        self.monitor = monitor
        self.mode = mode
        
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
    
    def save(self, 
             model: nn.Module,
             epoch: int,
             metrics: Dict[str, float],
             optimizer_state: Optional[Dict] = None,
             scheduler_state: Optional[Dict] = None) -> bool:
        """Sauvegarde un checkpoint."""
        
        current_score = metrics.get(self.monitor, None)
        is_best = False
        
        if current_score is not None:
            if self.mode == 'min':
                is_best = current_score < self.best_score
            else:
                is_best = current_score > self.best_score
            
            if is_best:
                self.best_score = current_score
                self.best_epoch = epoch
        
        # Sauvegarder le meilleur modèle
        if self.save_best and is_best:
            best_path = self.checkpoint_dir / f"{self.model_name}_best.pth"
            save_model(
                model, str(best_path), epoch, 
                optimizer_state, scheduler_state, 
                current_score, metrics
            )
        
        # Sauvegarder le dernier modèle
        if self.save_last:
            last_path = self.checkpoint_dir / f"{self.model_name}_last.pth"
            save_model(
                model, str(last_path), epoch,
                optimizer_state, scheduler_state,
                current_score, metrics
            )
        
        return is_best
    
    def get_best_checkpoint_path(self) -> str:
        """Retourne le chemin du meilleur checkpoint."""
        return str(self.checkpoint_dir / f"{self.model_name}_best.pth")
    
    def get_last_checkpoint_path(self) -> str:
        """Retourne le chemin du dernier checkpoint."""
        return str(self.checkpoint_dir / f"{self.model_name}_last.pth")


if __name__ == "__main__":
    # Tests des utilitaires
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test d'un modèle simple
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 3, 3, padding=1),
        nn.Tanh()
    ).to(device)
    
    # Test des fonctions utilitaires
    print("Informations du device:")
    print(get_device_info())
    
    print("\nParamètres du modèle:")
    print(count_parameters(model))
    
    print("\nTaille du modèle:")
    print(get_model_size(model))
    
    # Test de sauvegarde/chargement
    test_path = "test_model.pth"
    save_model(model, test_path, epoch=1, loss=0.5)
    
    # Créer un nouveau modèle et charger
    new_model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 3, 3, padding=1),
        nn.Tanh()
    ).to(device)
    
    epoch, _, _, loss, _ = load_model(new_model, test_path, device)
    print(f"\nModèle chargé - Époque: {epoch}, Perte: {loss}")
    
    # Nettoyer
    if os.path.exists(test_path):
        os.remove(test_path)
    
    logger.info("Tests des utilitaires terminés")