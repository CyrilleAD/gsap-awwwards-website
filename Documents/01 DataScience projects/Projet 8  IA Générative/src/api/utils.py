"""Utilitaires pour l'API GAN."""

import base64
import io
import time
from typing import List, Optional, Tuple, Union
from PIL import Image
import torch
import torch.nn.functional as F
import numpy as np
from loguru import logger
from fastapi import HTTPException
from contextlib import asynccontextmanager
import psutil
import gc

from .models import ImageFormat, GeneratedImage


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convertit un tensor PyTorch en image PIL.
    
    Args:
        tensor: Tensor de forme (C, H, W) ou (B, C, H, W)
    
    Returns:
        Image PIL
    """
    # Gérer les batches
    if tensor.dim() == 4:
        tensor = tensor[0]  # Prendre la première image du batch
    
    # Normaliser de [-1, 1] à [0, 1]
    tensor = (tensor + 1) / 2
    tensor = torch.clamp(tensor, 0, 1)
    
    # Convertir en numpy
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    numpy_image = tensor.detach().numpy()
    
    # Réorganiser les dimensions (C, H, W) -> (H, W, C)
    numpy_image = np.transpose(numpy_image, (1, 2, 0))
    
    # Convertir en uint8
    numpy_image = (numpy_image * 255).astype(np.uint8)
    
    # Créer l'image PIL
    if numpy_image.shape[2] == 1:
        # Image en niveaux de gris
        image = Image.fromarray(numpy_image.squeeze(), mode='L')
    else:
        # Image couleur
        image = Image.fromarray(numpy_image, mode='RGB')
    
    return image


def pil_to_base64(image: Image.Image, format: ImageFormat = ImageFormat.PNG, quality: int = 95) -> str:
    """Convertit une image PIL en string base64.
    
    Args:
        image: Image PIL
        format: Format de sortie
        quality: Qualité JPEG (si applicable)
    
    Returns:
        String base64
    """
    buffer = io.BytesIO()
    
    # Paramètres de sauvegarde
    save_kwargs = {}
    if format == ImageFormat.JPEG:
        save_kwargs['quality'] = quality
        save_kwargs['optimize'] = True
        # Convertir en RGB si nécessaire
        if image.mode in ('RGBA', 'LA', 'P'):
            image = image.convert('RGB')
    elif format == ImageFormat.WEBP:
        save_kwargs['quality'] = quality
        save_kwargs['optimize'] = True
    
    # Sauvegarder dans le buffer
    image.save(buffer, format=format.value.upper(), **save_kwargs)
    
    # Encoder en base64
    image_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return image_data


def base64_to_pil(base64_string: str) -> Image.Image:
    """Convertit une string base64 en image PIL.
    
    Args:
        base64_string: String base64
    
    Returns:
        Image PIL
    """
    try:
        # Décoder le base64
        image_data = base64.b64decode(base64_string)
        
        # Créer l'image PIL
        image = Image.open(io.BytesIO(image_data))
        
        # Convertir en RGB si nécessaire
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return image
        
    except Exception as e:
        raise ValueError(f"Erreur lors de la conversion base64 vers PIL: {e}")


def pil_to_tensor(image: Image.Image, device: str = 'cuda') -> torch.Tensor:
    """Convertit une image PIL en tensor PyTorch.
    
    Args:
        image: Image PIL
        device: Device PyTorch
    
    Returns:
        Tensor de forme (1, C, H, W)
    """
    # Convertir en numpy
    numpy_image = np.array(image)
    
    # Normaliser de [0, 255] à [0, 1]
    numpy_image = numpy_image.astype(np.float32) / 255.0
    
    # Réorganiser les dimensions (H, W, C) -> (C, H, W)
    if len(numpy_image.shape) == 3:
        numpy_image = np.transpose(numpy_image, (2, 0, 1))
    else:
        # Image en niveaux de gris
        numpy_image = np.expand_dims(numpy_image, axis=0)
    
    # Convertir en tensor
    tensor = torch.from_numpy(numpy_image)
    
    # Ajouter la dimension batch
    tensor = tensor.unsqueeze(0)
    
    # Normaliser de [0, 1] à [-1, 1]
    tensor = tensor * 2 - 1
    
    return tensor.to(device)


def resize_image(image: Image.Image, size: Tuple[int, int], maintain_aspect: bool = True) -> Image.Image:
    """Redimensionne une image.
    
    Args:
        image: Image PIL
        size: Taille cible (width, height)
        maintain_aspect: Maintenir le ratio d'aspect
    
    Returns:
        Image redimensionnée
    """
    if maintain_aspect:
        image.thumbnail(size, Image.Resampling.LANCZOS)
        
        # Créer une nouvelle image avec la taille exacte
        new_image = Image.new('RGB', size, (255, 255, 255))
        
        # Centrer l'image redimensionnée
        x = (size[0] - image.width) // 2
        y = (size[1] - image.height) // 2
        new_image.paste(image, (x, y))
        
        return new_image
    else:
        return image.resize(size, Image.Resampling.LANCZOS)


def interpolate_latent_vectors(
    start_vector: torch.Tensor,
    end_vector: torch.Tensor,
    steps: int,
    interpolation_type: str = 'linear'
) -> torch.Tensor:
    """Interpole entre deux vecteurs latents.
    
    Args:
        start_vector: Vecteur de départ
        end_vector: Vecteur d'arrivée
        steps: Nombre d'étapes
        interpolation_type: Type d'interpolation
    
    Returns:
        Tensor des vecteurs interpolés
    """
    if interpolation_type == 'linear':
        # Interpolation linéaire
        alphas = torch.linspace(0, 1, steps, device=start_vector.device)
        alphas = alphas.view(-1, 1)  # (steps, 1)
        
        interpolated = (1 - alphas) * start_vector + alphas * end_vector
        
    elif interpolation_type in ['spherical', 'slerp']:
        # Interpolation sphérique (SLERP)
        start_norm = F.normalize(start_vector, dim=-1)
        end_norm = F.normalize(end_vector, dim=-1)
        
        # Calculer l'angle entre les vecteurs
        dot_product = torch.sum(start_norm * end_norm, dim=-1, keepdim=True)
        dot_product = torch.clamp(dot_product, -1, 1)
        omega = torch.acos(dot_product)
        
        # Éviter la division par zéro
        sin_omega = torch.sin(omega)
        sin_omega = torch.where(sin_omega < 1e-6, torch.ones_like(sin_omega), sin_omega)
        
        alphas = torch.linspace(0, 1, steps, device=start_vector.device)
        alphas = alphas.view(-1, 1)
        
        # SLERP
        interpolated = (
            torch.sin((1 - alphas) * omega) / sin_omega * start_norm +
            torch.sin(alphas * omega) / sin_omega * end_norm
        )
        
        # Restaurer la magnitude originale
        start_mag = torch.norm(start_vector, dim=-1, keepdim=True)
        end_mag = torch.norm(end_vector, dim=-1, keepdim=True)
        mag_interpolated = (1 - alphas) * start_mag + alphas * end_mag
        
        interpolated = interpolated * mag_interpolated
        
    else:
        raise ValueError(f"Type d'interpolation non supporté: {interpolation_type}")
    
    return interpolated


def create_image_grid(images: List[Image.Image], grid_size: Optional[Tuple[int, int]] = None) -> Image.Image:
    """Crée une grille d'images.
    
    Args:
        images: Liste d'images PIL
        grid_size: Taille de la grille (cols, rows)
    
    Returns:
        Image grille
    """
    if not images:
        raise ValueError("Liste d'images vide")
    
    # Déterminer la taille de la grille
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(len(images))))
        rows = int(np.ceil(len(images) / cols))
    else:
        cols, rows = grid_size
    
    # Taille des images individuelles
    img_width, img_height = images[0].size
    
    # Créer l'image grille
    grid_width = cols * img_width
    grid_height = rows * img_height
    grid_image = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    
    # Placer les images
    for i, image in enumerate(images):
        if i >= cols * rows:
            break
        
        row = i // cols
        col = i % cols
        
        x = col * img_width
        y = row * img_height
        
        grid_image.paste(image, (x, y))
    
    return grid_image


def validate_latent_vector(vector: List[float], expected_dim: int) -> torch.Tensor:
    """Valide et convertit un vecteur latent.
    
    Args:
        vector: Vecteur latent
        expected_dim: Dimension attendue
    
    Returns:
        Tensor validé
    """
    if len(vector) != expected_dim:
        raise ValueError(f"Dimension du vecteur latent incorrecte: {len(vector)} != {expected_dim}")
    
    tensor = torch.tensor(vector, dtype=torch.float32)
    
    # Vérifier les valeurs
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        raise ValueError("Le vecteur latent contient des valeurs invalides (NaN ou Inf)")
    
    return tensor


def set_seed(seed: int):
    """Définit la graine aléatoire pour la reproductibilité.
    
    Args:
        seed: Graine aléatoire
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def get_device_info() -> dict:
    """Obtient les informations sur le device.
    
    Returns:
        Dictionnaire avec les informations
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else None
    }
    
    if torch.cuda.is_available():
        info['memory_allocated'] = torch.cuda.memory_allocated() / 1024**3  # GB
        info['memory_reserved'] = torch.cuda.memory_reserved() / 1024**3  # GB
        info['max_memory'] = torch.cuda.max_memory_allocated() / 1024**3  # GB
    
    return info


def get_system_info() -> dict:
    """Obtient les informations système.
    
    Returns:
        Dictionnaire avec les informations
    """
    return {
        'cpu_percent': psutil.cpu_percent(),
        'memory_percent': psutil.virtual_memory().percent,
        'memory_available': psutil.virtual_memory().available / 1024**3,  # GB
        'disk_usage': psutil.disk_usage('/').percent if hasattr(psutil.disk_usage('/'), 'percent') else 0
    }


def cleanup_memory():
    """Nettoie la mémoire."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Timer:
    """Contexte manager pour mesurer le temps."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
    
    @property
    def elapsed(self) -> float:
        """Temps écoulé en secondes."""
        if self.end_time is None:
            return time.time() - self.start_time
        return self.end_time - self.start_time


@asynccontextmanager
async def async_timer():
    """Timer asynchrone."""
    start_time = time.time()
    try:
        yield lambda: time.time() - start_time
    finally:
        pass


def handle_api_error(error: Exception) -> HTTPException:
    """Gère les erreurs de l'API.
    
    Args:
        error: Exception
    
    Returns:
        HTTPException appropriée
    """
    if isinstance(error, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(error))
    elif isinstance(error, ValueError):
        return HTTPException(status_code=400, detail=str(error))
    elif isinstance(error, KeyError):
        return HTTPException(status_code=404, detail=f"Ressource non trouvée: {error}")
    elif isinstance(error, torch.cuda.OutOfMemoryError):
        return HTTPException(status_code=507, detail="Mémoire GPU insuffisante")
    elif isinstance(error, RuntimeError):
        return HTTPException(status_code=500, detail=f"Erreur d'exécution: {error}")
    else:
        logger.error(f"Erreur non gérée: {type(error).__name__}: {error}")
        return HTTPException(status_code=500, detail="Erreur interne du serveur")


def create_generated_image(
    image: Image.Image,
    format: ImageFormat = ImageFormat.PNG,
    quality: int = 95,
    seed: Optional[int] = None,
    latent_vector: Optional[List[float]] = None,
    generation_time: float = 0.0
) -> GeneratedImage:
    """Crée un objet GeneratedImage.
    
    Args:
        image: Image PIL
        format: Format de l'image
        quality: Qualité (pour JPEG)
        seed: Graine utilisée
        latent_vector: Vecteur latent utilisé
        generation_time: Temps de génération
    
    Returns:
        Objet GeneratedImage
    """
    image_data = pil_to_base64(image, format, quality)
    
    return GeneratedImage(
        image_data=image_data,
        format=format,
        seed=seed,
        latent_vector=latent_vector,
        generation_time=generation_time
    )


def batch_process_images(
    images: List[Image.Image],
    process_func,
    batch_size: int = 4,
    **kwargs
) -> List[Image.Image]:
    """Traite les images par batch.
    
    Args:
        images: Liste d'images
        process_func: Fonction de traitement
        batch_size: Taille du batch
        **kwargs: Arguments pour la fonction
    
    Returns:
        Liste d'images traitées
    """
    processed_images = []
    
    for i in range(0, len(images), batch_size):
        batch = images[i:i + batch_size]
        batch_processed = process_func(batch, **kwargs)
        processed_images.extend(batch_processed)
    
    return processed_images


if __name__ == "__main__":
    # Tests des utilitaires
    
    # Test de conversion tensor -> PIL -> base64
    test_tensor = torch.randn(1, 3, 64, 64)
    test_image = tensor_to_pil(test_tensor)
    test_base64 = pil_to_base64(test_image)
    
    logger.info(f"Taille de l'image: {test_image.size}")
    logger.info(f"Longueur base64: {len(test_base64)}")
    
    # Test d'interpolation
    start_vec = torch.randn(1, 100)
    end_vec = torch.randn(1, 100)
    interpolated = interpolate_latent_vectors(start_vec, end_vec, 5)
    
    logger.info(f"Forme interpolée: {interpolated.shape}")
    
    # Test des informations système
    device_info = get_device_info()
    system_info = get_system_info()
    
    logger.info(f"Device info: {device_info}")
    logger.info(f"System info: {system_info}")