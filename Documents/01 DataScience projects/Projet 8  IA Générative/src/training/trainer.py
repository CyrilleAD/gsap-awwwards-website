"""Classes d'entraînement pour les modèles GAN."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Any, Callable
import time
from pathlib import Path
from loguru import logger
import numpy as np
from tqdm import tqdm
from abc import ABC, abstractmethod

from ..models.base_gan import BaseGAN
from ..models.dcgan import DCGAN
from ..models.cyclegan import CycleGAN
from ..models.utils import save_model, load_model, clear_gpu_memory
from .callbacks import TrainingCallback
from .metrics import GANMetricsEvaluator


class BaseTrainer(ABC):
    """Classe de base pour l'entraînement des GAN."""
    
    def __init__(self,
                 model: nn.Module,
                 device: str = 'cuda',
                 checkpoint_dir: str = 'checkpoints',
                 log_interval: int = 100,
                 save_interval: int = 1000):
        
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_interval = log_interval
        self.save_interval = save_interval
        
        # État d'entraînement
        self.current_epoch = 0
        self.global_step = 0
        self.training_history = []
        
        # Callbacks
        self.callbacks: List[TrainingCallback] = []
        
        # Métriques
        self.metrics = GANMetricsEvaluator(device=device)
        
        logger.info(f"Trainer initialisé pour {model.__class__.__name__}")
    
    def add_callback(self, callback: TrainingCallback):
        """Ajoute un callback à l'entraînement."""
        self.callbacks.append(callback)
        callback.set_trainer(self)
    
    def remove_callback(self, callback: TrainingCallback):
        """Supprime un callback de l'entraînement."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def _call_callbacks(self, event: str, **kwargs):
        """Appelle tous les callbacks pour un événement donné."""
        for callback in self.callbacks:
            if hasattr(callback, event):
                getattr(callback, event)(**kwargs)
    
    @abstractmethod
    def train_step(self, batch: Any) -> Dict[str, float]:
        """Effectue une étape d'entraînement."""
        pass
    
    @abstractmethod
    def validate_step(self, batch: Any) -> Dict[str, float]:
        """Effectue une étape de validation."""
        pass
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Entraîne le modèle pour une époque."""
        self.model.train()
        epoch_losses = {}
        num_batches = len(dataloader)
        
        # Callbacks de début d'époque
        self._call_callbacks('on_epoch_start', epoch=self.current_epoch)
        
        with tqdm(dataloader, desc=f'Epoch {self.current_epoch}') as pbar:
            for batch_idx, batch in enumerate(pbar):
                # Callbacks de début de batch
                self._call_callbacks('on_batch_start', 
                                   batch_idx=batch_idx, 
                                   batch=batch)
                
                # Étape d'entraînement
                step_losses = self.train_step(batch)
                
                # Accumuler les pertes
                for key, value in step_losses.items():
                    if key not in epoch_losses:
                        epoch_losses[key] = []
                    epoch_losses[key].append(value)
                
                # Mise à jour de la barre de progression
                pbar.set_postfix({k: f'{v:.4f}' for k, v in step_losses.items()})
                
                # Log périodique
                if self.global_step % self.log_interval == 0:
                    self._call_callbacks('on_log', 
                                       step=self.global_step,
                                       losses=step_losses)
                
                # Sauvegarde périodique
                if self.global_step % self.save_interval == 0:
                    self.save_checkpoint(f'step_{self.global_step}.pth')
                
                # Callbacks de fin de batch
                self._call_callbacks('on_batch_end',
                                   batch_idx=batch_idx,
                                   losses=step_losses)
                
                self.global_step += 1
        
        # Moyenner les pertes de l'époque
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        
        # Callbacks de fin d'époque
        self._call_callbacks('on_epoch_end',
                           epoch=self.current_epoch,
                           losses=avg_losses)
        
        return avg_losses
    
    def validate_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Valide le modèle pour une époque."""
        self.model.eval()
        epoch_losses = {}
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(dataloader, desc='Validation')):
                step_losses = self.validate_step(batch)
                
                # Accumuler les pertes
                for key, value in step_losses.items():
                    if key not in epoch_losses:
                        epoch_losses[key] = []
                    epoch_losses[key].append(value)
        
        # Moyenner les pertes
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        
        return avg_losses
    
    def fit(self,
            train_dataloader: DataLoader,
            val_dataloader: Optional[DataLoader] = None,
            epochs: int = 100,
            start_epoch: int = 0) -> Dict[str, List[float]]:
        """Entraîne le modèle."""
        
        logger.info(f"Début de l'entraînement pour {epochs} époques")
        
        # Callbacks de début d'entraînement
        self._call_callbacks('on_train_start')
        
        try:
            for epoch in range(start_epoch, epochs):
                self.current_epoch = epoch
                
                # Entraînement
                train_losses = self.train_epoch(train_dataloader)
                
                # Validation
                val_losses = {}
                if val_dataloader is not None:
                    val_losses = self.validate_epoch(val_dataloader)
                
                # Enregistrer l'historique
                epoch_history = {
                    'epoch': epoch,
                    'train': train_losses,
                    'val': val_losses
                }
                self.training_history.append(epoch_history)
                
                # Log de l'époque
                logger.info(f"Époque {epoch}: Train {train_losses}, Val {val_losses}")
                
                # Callbacks de validation
                if val_losses:
                    self._call_callbacks('on_validation_end',
                                       epoch=epoch,
                                       val_losses=val_losses)
        
        except KeyboardInterrupt:
            logger.info("Entraînement interrompu par l'utilisateur")
        
        except Exception as e:
            logger.error(f"Erreur pendant l'entraînement: {e}")
            raise
        
        finally:
            # Callbacks de fin d'entraînement
            self._call_callbacks('on_train_end')
            
            # Sauvegarde finale
            self.save_checkpoint('final_model.pth')
        
        return self.get_training_history()
    
    def save_checkpoint(self, filename: str):
        """Sauvegarde un checkpoint."""
        filepath = self.checkpoint_dir / filename
        
        checkpoint_data = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'training_history': self.training_history
        }
        
        # Sauvegarder le modèle avec les métadonnées
        save_model(
            self.model,
            str(filepath),
            epoch=self.current_epoch,
            config=checkpoint_data
        )
    
    def load_checkpoint(self, filepath: str):
        """Charge un checkpoint."""
        epoch, _, _, _, config = load_model(self.model, filepath, self.device)
        
        if config:
            self.current_epoch = config.get('epoch', 0)
            self.global_step = config.get('global_step', 0)
            self.training_history = config.get('training_history', [])
        
        logger.info(f"Checkpoint chargé: époque {epoch}")
        return epoch
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """Retourne l'historique d'entraînement formaté."""
        history = {'epochs': []}
        
        for epoch_data in self.training_history:
            history['epochs'].append(epoch_data['epoch'])
            
            # Pertes d'entraînement
            for key, value in epoch_data['train'].items():
                train_key = f'train_{key}'
                if train_key not in history:
                    history[train_key] = []
                history[train_key].append(value)
            
            # Pertes de validation
            for key, value in epoch_data['val'].items():
                val_key = f'val_{key}'
                if val_key not in history:
                    history[val_key] = []
                history[val_key].append(value)
        
        return history


class GANTrainer(BaseTrainer):
    """Trainer pour GAN standard."""
    
    def __init__(self,
                 model: BaseGAN,
                 generator_optimizer: optim.Optimizer,
                 discriminator_optimizer: optim.Optimizer,
                 generator_scheduler: Optional[Any] = None,
                 discriminator_scheduler: Optional[Any] = None,
                 **kwargs):
        
        super().__init__(model, **kwargs)
        
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.generator_scheduler = generator_scheduler
        self.discriminator_scheduler = discriminator_scheduler
        
        # Fréquence d'entraînement
        self.d_train_freq = 1
        self.g_train_freq = 1
    
    def train_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """Étape d'entraînement pour GAN."""
        real_images = batch.to(self.device)
        batch_size = real_images.size(0)
        
        losses = {}
        
        # Entraîner le discriminateur
        if self.global_step % self.d_train_freq == 0:
            self.discriminator_optimizer.zero_grad()
            
            # Images réelles
            real_pred = self.model.discriminate(real_images)
            real_loss = self.model.adversarial_loss(real_pred, True)
            
            # Images fausses
            noise = self.model.generate_noise(batch_size)
            fake_images = self.model.generate(noise)
            fake_pred = self.model.discriminate(fake_images.detach())
            fake_loss = self.model.adversarial_loss(fake_pred, False)
            
            # Perte totale du discriminateur
            d_loss = (real_loss + fake_loss) * 0.5
            d_loss.backward()
            self.discriminator_optimizer.step()
            
            losses['d_loss'] = d_loss.item()
            losses['d_real'] = real_loss.item()
            losses['d_fake'] = fake_loss.item()
        
        # Entraîner le générateur
        if self.global_step % self.g_train_freq == 0:
            self.generator_optimizer.zero_grad()
            
            # Générer des images
            noise = self.model.generate_noise(batch_size)
            fake_images = self.model.generate(noise)
            fake_pred = self.model.discriminate(fake_images)
            
            # Perte du générateur
            g_loss = self.model.adversarial_loss(fake_pred, True)
            g_loss.backward()
            self.generator_optimizer.step()
            
            losses['g_loss'] = g_loss.item()
        
        # Mise à jour des schedulers
        if self.generator_scheduler:
            self.generator_scheduler.step()
        if self.discriminator_scheduler:
            self.discriminator_scheduler.step()
        
        return losses
    
    def validate_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """Étape de validation pour GAN."""
        real_images = batch.to(self.device)
        batch_size = real_images.size(0)
        
        # Générer des images
        noise = self.model.generate_noise(batch_size)
        fake_images = self.model.generate(noise)
        
        # Calculer les pertes
        real_pred = self.model.discriminate(real_images)
        fake_pred = self.model.discriminate(fake_images)
        
        real_loss = self.model.adversarial_loss(real_pred, True)
        fake_loss = self.model.adversarial_loss(fake_pred, False)
        g_loss = self.model.adversarial_loss(fake_pred, True)
        
        return {
            'val_d_loss': (real_loss + fake_loss).item() * 0.5,
            'val_g_loss': g_loss.item()
        }


class DCGANTrainer(GANTrainer):
    """Trainer spécialisé pour DCGAN."""
    
    def __init__(self, model: DCGAN, **kwargs):
        super().__init__(model, **kwargs)
        
        # Paramètres spécifiques à DCGAN
        self.use_gradient_penalty = False
        self.lambda_gp = 10.0
    
    def train_step(self, batch: torch.Tensor) -> Dict[str, float]:
        """Étape d'entraînement pour DCGAN avec améliorations."""
        losses = super().train_step(batch)
        
        # Ajouter des métriques spécifiques à DCGAN
        if self.global_step % (self.log_interval * 10) == 0:
            real_images = batch.to(self.device)
            batch_size = min(8, real_images.size(0))
            
            # Générer des échantillons pour analyse
            with torch.no_grad():
                noise = self.model.generate_noise(batch_size)
                fake_images = self.model.generate(noise)
                
                # Calculer la diversité
                diversity = self.model.calculate_diversity(fake_images)
                losses['diversity'] = diversity
        
        return losses


class CycleGANTrainer(BaseTrainer):
    """Trainer pour CycleGAN."""
    
    def __init__(self,
                 model: CycleGAN,
                 generator_optimizer: optim.Optimizer,
                 discriminator_optimizer: optim.Optimizer,
                 generator_scheduler: Optional[Any] = None,
                 discriminator_scheduler: Optional[Any] = None,
                 **kwargs):
        
        super().__init__(model, **kwargs)
        
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.generator_scheduler = generator_scheduler
        self.discriminator_scheduler = discriminator_scheduler
    
    def train_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
        """Étape d'entraînement pour CycleGAN."""
        real_A, real_B = batch
        real_A = real_A.to(self.device)
        real_B = real_B.to(self.device)
        
        losses = {}
        
        # Entraîner les générateurs
        self.generator_optimizer.zero_grad()
        
        g_loss, g_losses = self.model.compute_generator_loss(real_A, real_B)
        g_loss.backward()
        self.generator_optimizer.step()
        
        losses.update(g_losses)
        losses['g_total'] = g_loss.item()
        
        # Entraîner les discriminateurs
        self.discriminator_optimizer.zero_grad()
        
        # Forward pass pour obtenir les images générées
        with torch.no_grad():
            gen_outputs = self.model.forward_generators(real_A, real_B)
        
        d_loss, d_losses = self.model.compute_discriminator_loss(
            real_A, real_B, gen_outputs['fake_A'], gen_outputs['fake_B']
        )
        d_loss.backward()
        self.discriminator_optimizer.step()
        
        losses.update(d_losses)
        losses['d_total'] = d_loss.item()
        
        # Mise à jour des schedulers
        if self.generator_scheduler:
            self.generator_scheduler.step()
        if self.discriminator_scheduler:
            self.discriminator_scheduler.step()
        
        return losses
    
    def validate_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
        """Étape de validation pour CycleGAN."""
        real_A, real_B = batch
        real_A = real_A.to(self.device)
        real_B = real_B.to(self.device)
        
        # Calculer les pertes sans gradients
        g_loss, g_losses = self.model.compute_generator_loss(real_A, real_B)
        
        gen_outputs = self.model.forward_generators(real_A, real_B)
        d_loss, d_losses = self.model.compute_discriminator_loss(
            real_A, real_B, gen_outputs['fake_A'], gen_outputs['fake_B']
        )
        
        val_losses = {f'val_{k}': v for k, v in g_losses.items()}
        val_losses.update({f'val_{k}': v for k, v in d_losses.items()})
        val_losses['val_g_total'] = g_loss.item()
        val_losses['val_d_total'] = d_loss.item()
        
        return val_losses


if __name__ == "__main__":
    # Test des trainers
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test avec un modèle DCGAN simple
    from ..models.dcgan import DCGAN
    
    model = DCGAN(
        latent_dim=100,
        img_channels=3,
        img_size=64,
        device=device
    )
    
    # Optimizers
    g_optimizer = optim.Adam(model.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(model.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    # Trainer
    trainer = DCGANTrainer(
        model=model,
        generator_optimizer=g_optimizer,
        discriminator_optimizer=d_optimizer,
        device=device
    )
    
    # Test avec des données factices
    fake_data = torch.randn(4, 3, 64, 64, device=device)
    losses = trainer.train_step(fake_data)
    
    print(f"Pertes d'entraînement: {losses}")
    
    logger.info("Tests des trainers terminés")