"""Utilitaires pour l'entraînement des modèles GAN."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    StepLR, ExponentialLR, CosineAnnealingLR, 
    ReduceLROnPlateau, CyclicLR, OneCycleLR
)
from typing import Dict, Any, Optional, Tuple, List, Union
import json
import pickle
from pathlib import Path
from loguru import logger
import numpy as np
from datetime import datetime
import random


def create_optimizer(model_parameters,
                    optimizer_type: str = 'adam',
                    learning_rate: float = 0.0002,
                    **kwargs) -> optim.Optimizer:
    """Crée un optimiseur pour l'entraînement.
    
    Args:
        model_parameters: Paramètres du modèle
        optimizer_type: Type d'optimiseur ('adam', 'sgd', 'rmsprop', 'adamw')
        learning_rate: Taux d'apprentissage
        **kwargs: Arguments supplémentaires pour l'optimiseur
    
    Returns:
        Optimiseur configuré
    """
    optimizer_type = optimizer_type.lower()
    
    if optimizer_type == 'adam':
        beta1 = kwargs.get('beta1', 0.5)
        beta2 = kwargs.get('beta2', 0.999)
        weight_decay = kwargs.get('weight_decay', 0.0)
        
        optimizer = optim.Adam(
            model_parameters,
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=weight_decay
        )
        
    elif optimizer_type == 'adamw':
        beta1 = kwargs.get('beta1', 0.9)
        beta2 = kwargs.get('beta2', 0.999)
        weight_decay = kwargs.get('weight_decay', 0.01)
        
        optimizer = optim.AdamW(
            model_parameters,
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=weight_decay
        )
        
    elif optimizer_type == 'sgd':
        momentum = kwargs.get('momentum', 0.9)
        weight_decay = kwargs.get('weight_decay', 0.0)
        nesterov = kwargs.get('nesterov', False)
        
        optimizer = optim.SGD(
            model_parameters,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
        
    elif optimizer_type == 'rmsprop':
        alpha = kwargs.get('alpha', 0.99)
        eps = kwargs.get('eps', 1e-8)
        weight_decay = kwargs.get('weight_decay', 0.0)
        momentum = kwargs.get('momentum', 0.0)
        
        optimizer = optim.RMSprop(
            model_parameters,
            lr=learning_rate,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay,
            momentum=momentum
        )
        
    else:
        raise ValueError(f"Type d'optimiseur non supporté: {optimizer_type}")
    
    logger.info(f"Optimiseur créé: {optimizer_type} (lr={learning_rate})")
    return optimizer


def create_scheduler(optimizer: optim.Optimizer,
                    scheduler_type: str = 'step',
                    **kwargs) -> Optional[object]:
    """Crée un scheduler de taux d'apprentissage.
    
    Args:
        optimizer: Optimiseur
        scheduler_type: Type de scheduler
        **kwargs: Arguments pour le scheduler
    
    Returns:
        Scheduler configuré ou None
    """
    if scheduler_type is None or scheduler_type.lower() == 'none':
        return None
    
    scheduler_type = scheduler_type.lower()
    
    if scheduler_type == 'step':
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
        
    elif scheduler_type == 'exponential':
        gamma = kwargs.get('gamma', 0.95)
        scheduler = ExponentialLR(optimizer, gamma=gamma)
        
    elif scheduler_type == 'cosine':
        T_max = kwargs.get('T_max', 100)
        eta_min = kwargs.get('eta_min', 0)
        scheduler = CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        
    elif scheduler_type == 'plateau':
        mode = kwargs.get('mode', 'min')
        factor = kwargs.get('factor', 0.1)
        patience = kwargs.get('patience', 10)
        threshold = kwargs.get('threshold', 1e-4)
        
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            threshold=threshold
        )
        
    elif scheduler_type == 'cyclic':
        base_lr = kwargs.get('base_lr', 1e-5)
        max_lr = kwargs.get('max_lr', 1e-3)
        step_size_up = kwargs.get('step_size_up', 2000)
        mode = kwargs.get('mode', 'triangular')
        
        scheduler = CyclicLR(
            optimizer,
            base_lr=base_lr,
            max_lr=max_lr,
            step_size_up=step_size_up,
            mode=mode
        )
        
    elif scheduler_type == 'onecycle':
        max_lr = kwargs.get('max_lr', 1e-3)
        total_steps = kwargs.get('total_steps', 1000)
        pct_start = kwargs.get('pct_start', 0.3)
        
        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start
        )
        
    else:
        raise ValueError(f"Type de scheduler non supporté: {scheduler_type}")
    
    logger.info(f"Scheduler créé: {scheduler_type}")
    return scheduler


def set_random_seed(seed: int = 42):
    """Définit la graine aléatoire pour la reproductibilité.
    
    Args:
        seed: Graine aléatoire
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Pour une reproductibilité complète (peut ralentir l'entraînement)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    logger.info(f"Graine aléatoire définie: {seed}")


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Obtient le device optimal pour l'entraînement.
    
    Args:
        prefer_cuda: Préférer CUDA si disponible
    
    Returns:
        Device PyTorch
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"Utilisation de CUDA: {torch.cuda.get_device_name()}")
        logger.info(f"Mémoire GPU disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        logger.info("Utilisation du CPU")
    
    return device


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Compte les paramètres d'un modèle.
    
    Args:
        model: Modèle PyTorch
    
    Returns:
        Tuple (paramètres totaux, paramètres entraînables)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def get_model_size(model: nn.Module) -> float:
    """Calcule la taille d'un modèle en MB.
    
    Args:
        model: Modèle PyTorch
    
    Returns:
        Taille en MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def save_training_state(state: Dict[str, Any], filepath: str):
    """Sauvegarde l'état d'entraînement.
    
    Args:
        state: État à sauvegarder
        filepath: Chemin de sauvegarde
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Ajouter des métadonnées
    state['timestamp'] = datetime.now().isoformat()
    state['pytorch_version'] = torch.__version__
    
    torch.save(state, filepath)
    logger.info(f"État d'entraînement sauvegardé: {filepath}")


def load_training_state(filepath: str) -> Dict[str, Any]:
    """Charge l'état d'entraînement.
    
    Args:
        filepath: Chemin du fichier
    
    Returns:
        État chargé
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier d'état non trouvé: {filepath}")
    
    state = torch.load(filepath, map_location='cpu')
    logger.info(f"État d'entraînement chargé: {filepath}")
    
    return state


def create_training_config(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Crée une configuration d'entraînement validée.
    
    Args:
        config_dict: Configuration brute
    
    Returns:
        Configuration validée
    """
    default_config = {
        # Modèle
        'model_type': 'dcgan',
        'latent_dim': 100,
        'image_size': 64,
        'channels': 3,
        
        # Entraînement
        'batch_size': 64,
        'num_epochs': 100,
        'learning_rate': 0.0002,
        'beta1': 0.5,
        'beta2': 0.999,
        
        # Optimisation
        'optimizer_type': 'adam',
        'scheduler_type': 'step',
        'weight_decay': 0.0,
        
        # Régularisation
        'dropout': 0.0,
        'label_smoothing': 0.0,
        'noise_std': 0.0,
        
        # Logging
        'log_interval': 100,
        'save_interval': 10,
        'eval_interval': 5,
        
        # Chemins
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs',
        'output_dir': 'outputs',
        
        # Reproductibilité
        'seed': 42,
        'deterministic': False,
    }
    
    # Fusionner avec la configuration par défaut
    config = {**default_config, **config_dict}
    
    # Validation
    assert config['batch_size'] > 0, "batch_size doit être positif"
    assert config['num_epochs'] > 0, "num_epochs doit être positif"
    assert config['learning_rate'] > 0, "learning_rate doit être positif"
    assert config['latent_dim'] > 0, "latent_dim doit être positif"
    
    return config


def save_config(config: Dict[str, Any], filepath: str):
    """Sauvegarde la configuration.
    
    Args:
        config: Configuration
        filepath: Chemin de sauvegarde
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2, default=str)
    
    logger.info(f"Configuration sauvegardée: {filepath}")


def load_config(filepath: str) -> Dict[str, Any]:
    """Charge la configuration.
    
    Args:
        filepath: Chemin du fichier
    
    Returns:
        Configuration chargée
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier de configuration non trouvé: {filepath}")
    
    with open(filepath, 'r') as f:
        config = json.load(f)
    
    logger.info(f"Configuration chargée: {filepath}")
    return config


def calculate_gradient_norm(model: nn.Module) -> float:
    """Calcule la norme des gradients.
    
    Args:
        model: Modèle PyTorch
    
    Returns:
        Norme des gradients
    """
    total_norm = 0.0
    
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    
    total_norm = total_norm ** (1. / 2)
    return total_norm


def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    """Applique le gradient clipping.
    
    Args:
        model: Modèle PyTorch
        max_norm: Norme maximale
    
    Returns:
        Norme des gradients avant clipping
    """
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def freeze_model(model: nn.Module):
    """Gèle tous les paramètres d'un modèle.
    
    Args:
        model: Modèle à geler
    """
    for param in model.parameters():
        param.requires_grad = False
    
    logger.info(f"Modèle gelé: {model.__class__.__name__}")


def unfreeze_model(model: nn.Module):
    """Dégèle tous les paramètres d'un modèle.
    
    Args:
        model: Modèle à dégeler
    """
    for param in model.parameters():
        param.requires_grad = True
    
    logger.info(f"Modèle dégelé: {model.__class__.__name__}")


def get_memory_usage() -> Dict[str, float]:
    """Obtient l'utilisation mémoire GPU.
    
    Returns:
        Dictionnaire avec les statistiques mémoire
    """
    if not torch.cuda.is_available():
        return {'gpu_available': False}
    
    memory_allocated = torch.cuda.memory_allocated() / 1e9  # GB
    memory_reserved = torch.cuda.memory_reserved() / 1e9   # GB
    max_memory_allocated = torch.cuda.max_memory_allocated() / 1e9  # GB
    
    return {
        'gpu_available': True,
        'memory_allocated_gb': memory_allocated,
        'memory_reserved_gb': memory_reserved,
        'max_memory_allocated_gb': max_memory_allocated,
        'device_name': torch.cuda.get_device_name()
    }


def clear_gpu_memory():
    """Nettoie la mémoire GPU."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("Mémoire GPU nettoyée")


def warmup_scheduler(optimizer: optim.Optimizer, 
                    warmup_steps: int, 
                    target_lr: float) -> callable:
    """Crée un scheduler de warmup.
    
    Args:
        optimizer: Optimiseur
        warmup_steps: Nombre d'étapes de warmup
        target_lr: Taux d'apprentissage cible
    
    Returns:
        Fonction de scheduler
    """
    def scheduler_fn(step: int):
        if step < warmup_steps:
            lr = target_lr * (step + 1) / warmup_steps
        else:
            lr = target_lr
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    return scheduler_fn


def exponential_moving_average(model: nn.Module, 
                              ema_model: nn.Module, 
                              decay: float = 0.999):
    """Met à jour le modèle EMA.
    
    Args:
        model: Modèle source
        ema_model: Modèle EMA
        decay: Facteur de décroissance
    """
    with torch.no_grad():
        for param, ema_param in zip(model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1 - decay)


class TrainingTimer:
    """Chronomètre pour l'entraînement."""
    
    def __init__(self):
        self.start_time = None
        self.epoch_times = []
        self.batch_times = []
    
    def start_training(self):
        """Démarre le chronomètre d'entraînement."""
        self.start_time = datetime.now()
        logger.info(f"Entraînement démarré à {self.start_time.strftime('%H:%M:%S')}")
    
    def start_epoch(self):
        """Démarre le chronomètre d'époque."""
        self.epoch_start = datetime.now()
    
    def end_epoch(self):
        """Termine le chronomètre d'époque."""
        if hasattr(self, 'epoch_start'):
            epoch_time = (datetime.now() - self.epoch_start).total_seconds()
            self.epoch_times.append(epoch_time)
            return epoch_time
        return 0
    
    def get_stats(self) -> Dict[str, float]:
        """Obtient les statistiques de temps.
        
        Returns:
            Statistiques de temps
        """
        if not self.epoch_times:
            return {}
        
        total_time = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        avg_epoch_time = np.mean(self.epoch_times)
        
        return {
            'total_time_seconds': total_time,
            'total_time_hours': total_time / 3600,
            'avg_epoch_time_seconds': avg_epoch_time,
            'num_epochs_completed': len(self.epoch_times)
        }


if __name__ == "__main__":
    # Test des utilitaires
    logger.info("Test des utilitaires d'entraînement")
    
    # Test device
    device = get_device()
    logger.info(f"Device: {device}")
    
    # Test mémoire
    memory_stats = get_memory_usage()
    logger.info(f"Mémoire: {memory_stats}")
    
    # Test modèle simple
    model = nn.Linear(10, 1)
    total_params, trainable_params = count_parameters(model)
    model_size = get_model_size(model)
    
    logger.info(f"Paramètres: {total_params} total, {trainable_params} entraînables")
    logger.info(f"Taille du modèle: {model_size:.2f} MB")
    
    # Test optimiseur
    optimizer = create_optimizer(model.parameters(), 'adam', 0.001)
    scheduler = create_scheduler(optimizer, 'step')
    
    # Test configuration
    config = create_training_config({'batch_size': 32, 'num_epochs': 50})
    logger.info(f"Configuration: {config['batch_size']} batch, {config['num_epochs']} epochs")
    
    # Test timer
    timer = TrainingTimer()
    timer.start_training()
    timer.start_epoch()
    timer.end_epoch()
    stats = timer.get_stats()
    logger.info(f"Stats timer: {stats}")
    
    logger.info("Tests des utilitaires terminés")