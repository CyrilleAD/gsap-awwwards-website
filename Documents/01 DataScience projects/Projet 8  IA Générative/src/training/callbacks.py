"""Callbacks pour l'entraînement des modèles GAN."""

import torch
import numpy as np
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from pathlib import Path
import time
from loguru import logger
import matplotlib.pyplot as plt
import json
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    logger.warning("TensorBoard non disponible")

from ..models.utils import save_image_grid, create_comparison_grid


class TrainingCallback(ABC):
    """Classe de base pour les callbacks d'entraînement."""
    
    def __init__(self):
        self.trainer = None
    
    def set_trainer(self, trainer):
        """Définit la référence au trainer."""
        self.trainer = trainer
    
    def on_train_start(self, **kwargs):
        """Appelé au début de l'entraînement."""
        pass
    
    def on_train_end(self, **kwargs):
        """Appelé à la fin de l'entraînement."""
        pass
    
    def on_epoch_start(self, epoch: int, **kwargs):
        """Appelé au début de chaque époque."""
        pass
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Appelé à la fin de chaque époque."""
        pass
    
    def on_batch_start(self, batch_idx: int, batch: Any, **kwargs):
        """Appelé au début de chaque batch."""
        pass
    
    def on_batch_end(self, batch_idx: int, losses: Dict[str, float], **kwargs):
        """Appelé à la fin de chaque batch."""
        pass
    
    def on_validation_end(self, epoch: int, val_losses: Dict[str, float], **kwargs):
        """Appelé après la validation."""
        pass
    
    def on_log(self, step: int, losses: Dict[str, float], **kwargs):
        """Appelé lors du logging."""
        pass


class ModelCheckpointCallback(TrainingCallback):
    """Callback pour sauvegarder les meilleurs modèles."""
    
    def __init__(self,
                 checkpoint_dir: str,
                 monitor: str = 'g_loss',
                 mode: str = 'min',
                 save_best_only: bool = True,
                 save_freq: int = 1,
                 verbose: bool = True):
        
        super().__init__()
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.verbose = verbose
        
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
        
        logger.info(f"ModelCheckpoint: monitoring {monitor} ({mode})")
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Sauvegarde le modèle si nécessaire."""
        if epoch % self.save_freq != 0:
            return
        
        current_score = losses.get(self.monitor, None)
        if current_score is None:
            logger.warning(f"Métrique {self.monitor} non trouvée dans les pertes")
            return
        
        is_best = False
        if self.mode == 'min':
            is_best = current_score < self.best_score
        else:
            is_best = current_score > self.best_score
        
        if is_best:
            self.best_score = current_score
            self.best_epoch = epoch
            
            if self.verbose:
                logger.info(f"Nouveau meilleur modèle à l'époque {epoch}: {self.monitor}={current_score:.6f}")
        
        # Sauvegarder si c'est le meilleur ou si on sauvegarde tout
        if is_best or not self.save_best_only:
            filename = f"model_epoch_{epoch}.pth"
            if is_best:
                filename = "best_model.pth"
            
            filepath = self.checkpoint_dir / filename
            self.trainer.save_checkpoint(filename)
            
            if self.verbose:
                logger.info(f"Modèle sauvegardé: {filepath}")


class EarlyStopping(TrainingCallback):
    """Callback pour l'arrêt précoce."""
    
    def __init__(self,
                 monitor: str = 'val_g_loss',
                 patience: int = 10,
                 mode: str = 'min',
                 min_delta: float = 0.0,
                 verbose: bool = True):
        
        super().__init__()
        
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.verbose = verbose
        
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.wait = 0
        self.stopped_epoch = 0
        
        logger.info(f"EarlyStopping: monitoring {monitor} with patience {patience}")
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Vérifie si l'entraînement doit s'arrêter."""
        current_score = losses.get(self.monitor, None)
        if current_score is None:
            return
        
        if self.mode == 'min':
            improved = current_score < (self.best_score - self.min_delta)
        else:
            improved = current_score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = current_score
            self.wait = 0
        else:
            self.wait += 1
            
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                if self.verbose:
                    logger.info(f"Arrêt précoce à l'époque {epoch}")
                
                # Arrêter l'entraînement
                raise KeyboardInterrupt("Early stopping")


class LearningRateScheduler(TrainingCallback):
    """Callback pour ajuster le taux d'apprentissage."""
    
    def __init__(self,
                 scheduler_fn: callable,
                 monitor: str = 'g_loss',
                 verbose: bool = True):
        
        super().__init__()
        
        self.scheduler_fn = scheduler_fn
        self.monitor = monitor
        self.verbose = verbose
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Ajuste le taux d'apprentissage."""
        current_score = losses.get(self.monitor, None)
        if current_score is None:
            return
        
        # Appliquer le scheduler
        old_lr = self.trainer.generator_optimizer.param_groups[0]['lr']
        new_lr = self.scheduler_fn(epoch, current_score, old_lr)
        
        if new_lr != old_lr:
            for param_group in self.trainer.generator_optimizer.param_groups:
                param_group['lr'] = new_lr
            
            if hasattr(self.trainer, 'discriminator_optimizer'):
                for param_group in self.trainer.discriminator_optimizer.param_groups:
                    param_group['lr'] = new_lr
            
            if self.verbose:
                logger.info(f"Taux d'apprentissage ajusté: {old_lr:.6f} -> {new_lr:.6f}")


class ImageSaver(TrainingCallback):
    """Callback pour sauvegarder des images générées."""
    
    def __init__(self,
                 save_dir: str,
                 save_freq: int = 10,
                 num_samples: int = 16,
                 fixed_noise: Optional[torch.Tensor] = None,
                 normalize: bool = True):
        
        super().__init__()
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.save_freq = save_freq
        self.num_samples = num_samples
        self.fixed_noise = fixed_noise
        self.normalize = normalize
        
        logger.info(f"ImageSaver: sauvegarde toutes les {save_freq} époques")
    
    def on_train_start(self, **kwargs):
        """Initialise le bruit fixe si nécessaire."""
        if self.fixed_noise is None and hasattr(self.trainer.model, 'generate_noise'):
            self.fixed_noise = self.trainer.model.generate_noise(self.num_samples)
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Sauvegarde des images générées."""
        if epoch % self.save_freq != 0:
            return
        
        self.trainer.model.eval()
        
        with torch.no_grad():
            if hasattr(self.trainer.model, 'generate') and self.fixed_noise is not None:
                # GAN standard
                fake_images = self.trainer.model.generate(self.fixed_noise)
                
                filepath = self.save_dir / f"generated_epoch_{epoch:04d}.png"
                save_image_grid(fake_images, str(filepath), normalize=self.normalize)
                
            elif hasattr(self.trainer.model, 'generator_A2B'):
                # CycleGAN - nécessite des images réelles
                # Cette partie sera complétée selon les besoins spécifiques
                pass
        
        self.trainer.model.train()


class MetricsLogger(TrainingCallback):
    """Callback pour logger les métriques."""
    
    def __init__(self,
                 log_file: str,
                 log_freq: int = 1):
        
        super().__init__()
        
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.log_freq = log_freq
        self.metrics_history = []
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Enregistre les métriques."""
        if epoch % self.log_freq != 0:
            return
        
        # Ajouter timestamp
        metrics = {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            **losses
        }
        
        self.metrics_history.append(metrics)
        
        # Sauvegarder dans le fichier
        with open(self.log_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
    
    def on_validation_end(self, epoch: int, val_losses: Dict[str, float], **kwargs):
        """Ajoute les métriques de validation."""
        if self.metrics_history and self.metrics_history[-1]['epoch'] == epoch:
            self.metrics_history[-1].update(val_losses)
            
            # Sauvegarder
            with open(self.log_file, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)


class TensorBoardLogger(TrainingCallback):
    """Callback pour logger avec TensorBoard."""
    
    def __init__(self,
                 log_dir: str,
                 log_freq: int = 100,
                 log_images: bool = True,
                 max_images: int = 8):
        
        super().__init__()
        
        if not TENSORBOARD_AVAILABLE:
            raise ImportError("TensorBoard n'est pas disponible")
        
        self.log_dir = Path(log_dir)
        self.log_freq = log_freq
        self.log_images = log_images
        self.max_images = max_images
        
        self.writer = None
        self.fixed_noise = None
    
    def on_train_start(self, **kwargs):
        """Initialise le writer TensorBoard."""
        self.writer = SummaryWriter(str(self.log_dir))
        
        # Créer du bruit fixe pour la génération d'images
        if self.log_images and hasattr(self.trainer.model, 'generate_noise'):
            self.fixed_noise = self.trainer.model.generate_noise(self.max_images)
        
        logger.info(f"TensorBoard logging initialisé: {self.log_dir}")
    
    def on_train_end(self, **kwargs):
        """Ferme le writer TensorBoard."""
        if self.writer:
            self.writer.close()
    
    def on_log(self, step: int, losses: Dict[str, float], **kwargs):
        """Log les pertes dans TensorBoard."""
        if not self.writer:
            return
        
        for name, value in losses.items():
            self.writer.add_scalar(f'Loss/{name}', value, step)
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Log les métriques d'époque."""
        if not self.writer:
            return
        
        # Log des pertes moyennes
        for name, value in losses.items():
            self.writer.add_scalar(f'Epoch/{name}', value, epoch)
        
        # Log des images générées
        if self.log_images and self.fixed_noise is not None:
            self._log_generated_images(epoch)
        
        # Log des histogrammes des poids
        self._log_model_weights(epoch)
    
    def on_validation_end(self, epoch: int, val_losses: Dict[str, float], **kwargs):
        """Log les métriques de validation."""
        if not self.writer:
            return
        
        for name, value in val_losses.items():
            self.writer.add_scalar(f'Validation/{name}', value, epoch)
    
    def _log_generated_images(self, epoch: int):
        """Log des images générées."""
        if not hasattr(self.trainer.model, 'generate'):
            return
        
        self.trainer.model.eval()
        
        with torch.no_grad():
            fake_images = self.trainer.model.generate(self.fixed_noise)
            
            # Normaliser les images
            fake_images = fake_images * 0.5 + 0.5  # De [-1, 1] à [0, 1]
            fake_images = torch.clamp(fake_images, 0, 1)
            
            # Log dans TensorBoard
            self.writer.add_images('Generated/Images', fake_images, epoch)
        
        self.trainer.model.train()
    
    def _log_model_weights(self, epoch: int):
        """Log les histogrammes des poids du modèle."""
        for name, param in self.trainer.model.named_parameters():
            if param.requires_grad:
                self.writer.add_histogram(f'Weights/{name}', param, epoch)
                if param.grad is not None:
                    self.writer.add_histogram(f'Gradients/{name}', param.grad, epoch)


class ProgressCallback(TrainingCallback):
    """Callback pour afficher la progression de l'entraînement."""
    
    def __init__(self, print_freq: int = 10):
        super().__init__()
        self.print_freq = print_freq
        self.start_time = None
        self.epoch_start_time = None
    
    def on_train_start(self, **kwargs):
        """Marque le début de l'entraînement."""
        self.start_time = time.time()
        logger.info("=" * 50)
        logger.info("DÉBUT DE L'ENTRAÎNEMENT")
        logger.info("=" * 50)
    
    def on_train_end(self, **kwargs):
        """Affiche le temps total d'entraînement."""
        if self.start_time:
            total_time = time.time() - self.start_time
            logger.info("=" * 50)
            logger.info(f"ENTRAÎNEMENT TERMINÉ - Temps total: {total_time:.2f}s")
            logger.info("=" * 50)
    
    def on_epoch_start(self, epoch: int, **kwargs):
        """Marque le début de l'époque."""
        self.epoch_start_time = time.time()
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Affiche le résumé de l'époque."""
        if epoch % self.print_freq == 0:
            epoch_time = time.time() - self.epoch_start_time if self.epoch_start_time else 0
            
            loss_str = ", ".join([f"{k}: {v:.6f}" for k, v in losses.items()])
            logger.info(f"Époque {epoch:4d} | Temps: {epoch_time:.2f}s | {loss_str}")


class LossPlotter(TrainingCallback):
    """Callback pour créer des graphiques des pertes."""
    
    def __init__(self,
                 save_dir: str,
                 plot_freq: int = 50,
                 figsize: tuple = (12, 8)):
        
        super().__init__()
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.plot_freq = plot_freq
        self.figsize = figsize
        
        self.train_history = {}
        self.val_history = {}
    
    def on_epoch_end(self, epoch: int, losses: Dict[str, float], **kwargs):
        """Enregistre les pertes d'entraînement."""
        for name, value in losses.items():
            if name not in self.train_history:
                self.train_history[name] = []
            self.train_history[name].append(value)
        
        if epoch % self.plot_freq == 0:
            self._create_plots(epoch)
    
    def on_validation_end(self, epoch: int, val_losses: Dict[str, float], **kwargs):
        """Enregistre les pertes de validation."""
        for name, value in val_losses.items():
            if name not in self.val_history:
                self.val_history[name] = []
            self.val_history[name].append(value)
    
    def _create_plots(self, epoch: int):
        """Crée les graphiques des pertes."""
        if not self.train_history:
            return
        
        # Créer une figure avec sous-graphiques
        num_metrics = len(self.train_history)
        cols = min(3, num_metrics)
        rows = (num_metrics + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize)
        if num_metrics == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, (metric_name, values) in enumerate(self.train_history.items()):
            ax = axes[i]
            
            epochs = list(range(len(values)))
            ax.plot(epochs, values, label=f'Train {metric_name}', linewidth=2)
            
            # Ajouter la validation si disponible
            val_metric = f'val_{metric_name}'
            if val_metric in self.val_history:
                val_epochs = list(range(len(self.val_history[val_metric])))
                ax.plot(val_epochs, self.val_history[val_metric], 
                       label=f'Val {metric_name}', linewidth=2, linestyle='--')
            
            ax.set_title(metric_name.replace('_', ' ').title())
            ax.set_xlabel('Époque')
            ax.set_ylabel('Perte')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Masquer les axes inutilisés
        for i in range(num_metrics, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        # Sauvegarder
        filepath = self.save_dir / f"losses_epoch_{epoch:04d}.png"
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Graphique des pertes sauvegardé: {filepath}")


if __name__ == "__main__":
    # Test des callbacks
    logger.info("Test des callbacks")
    
    # Test ModelCheckpoint
    checkpoint_cb = ModelCheckpointCallback(
        checkpoint_dir="test_checkpoints",
        monitor="g_loss",
        mode="min"
    )
    
    # Test EarlyStopping
    early_stop_cb = EarlyStopping(
        monitor="val_g_loss",
        patience=5,
        mode="min"
    )
    
    # Test MetricsLogger
    metrics_cb = MetricsLogger(
        log_file="test_metrics.json"
    )
    
    # Simuler des pertes
    test_losses = {
        'g_loss': 0.5,
        'd_loss': 0.3,
        'val_g_loss': 0.6
    }
    
    # Test des callbacks
    for epoch in range(5):
        checkpoint_cb.on_epoch_end(epoch, test_losses)
        metrics_cb.on_epoch_end(epoch, test_losses)
        
        # Modifier les pertes pour tester
        test_losses['g_loss'] *= 0.9
        test_losses['val_g_loss'] *= 0.95
    
    logger.info("Tests des callbacks terminés")