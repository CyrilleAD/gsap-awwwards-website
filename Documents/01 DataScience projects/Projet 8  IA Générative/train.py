#!/usr/bin/env python3
"""Script principal pour l'entraînement des modèles GAN."""

import argparse
import sys
from pathlib import Path
import torch
from loguru import logger
import warnings

# Ajouter le répertoire src au path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import Settings
from src.data import create_dataloader, create_gan_dataloader, ArtDataset, DatasetAnalyzer
from src.models import DCGAN, CycleGAN
from src.training import DCGANTrainer, CycleGANTrainer
from src.training.callbacks import (
    ModelCheckpointCallback,
    ImageSaver,
    MetricsLogger,
    LossPlotter,
    EarlyStopping
)
from src.training.utils import set_random_seed, get_device

# Supprimer les warnings
warnings.filterwarnings('ignore')


def setup_logging(log_level: str = "INFO"):
    """Configure le logging.
    
    Args:
        log_level: Niveau de log
    """
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level
    )
    
    # Log vers fichier
    logger.add(
        "logs/training_{time}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="100 MB"
    )


def analyze_dataset(config: Settings):
    """Analyse le dataset.
    
    Args:
        config: Configuration
    """
    logger.info("Analyse du dataset...")
    
    analyzer = DatasetAnalyzer(config.dataset_path, config.artists_csv_path)
    
    # Analyser la distribution des artistes
    artist_stats = analyzer.analyze_artist_distribution()
    logger.info(f"Nombre d'artistes: {len(artist_stats)}")
    
    # Analyser les images
    image_stats = analyzer.analyze_images()
    logger.info(f"Nombre total d'images: {image_stats.get('total_images', 0)}")
    logger.info(f"Taille moyenne: {image_stats.get('avg_size', 'N/A')}")
    
    # Générer le rapport
    report_path = config.logs_path / "dataset_analysis.json"
    analyzer.generate_report(str(report_path))
    logger.info(f"Rapport sauvegardé: {report_path}")


def train_dcgan(config: Settings, args):
    """Entraîne un modèle DCGAN.
    
    Args:
        config: Configuration
        args: Arguments de ligne de commande
    """
    logger.info("Entraînement DCGAN...")
    
    # Device - Forcer l'utilisation du GPU si disponible
    device = get_device(prefer_cuda=True)
    logger.info(f"Device utilisé: {device}")
    
    # Configuration GPU optimisée
    if device.type == 'cuda':
        # Optimiser la mémoire GPU
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        # Ajuster batch_size selon la VRAM disponible
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        
        if hasattr(args, 'batch_size') and args.batch_size:
            max_batch = args.batch_size
        else:
            max_batch = config.batch_size
            
        if vram_gb < 8:  # RTX 3060 Laptop GPU (6GB)
            config.batch_size = min(max_batch, 12)
        elif vram_gb < 12:  # RTX 3060/3070 (8-10GB)
            config.batch_size = min(max_batch, 16)
        else:  # RTX 4060 Ti et plus (16GB+)
            config.batch_size = min(max_batch, 24)
        
        logger.info(f"Configuration GPU activée - Batch size ajusté: {config.batch_size}")
        
        # Afficher les infos GPU
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU détecté: {gpu_name}")
        logger.info(f"VRAM disponible: {vram_gb:.1f} GB")
    
    # Seed
    if args.seed:
        set_random_seed(args.seed)
        logger.info(f"Seed défini: {args.seed}")
    
    # Dataset (utiliser create_gan_dataloader pour DCGAN)
    dataloader = create_gan_dataloader(
        data_dir=config.dataset_path,
        batch_size=config.batch_size,
        augment=True,
        max_images=None
    )
    
    logger.info(f"Dataset chargé: {len(dataloader)} batches")
    
    # Modèle
    model = DCGAN(
        latent_dim=config.latent_dim,
        image_size=config.image_size,
        feature_maps_g=config.generator_features,
        feature_maps_d=config.discriminator_features,
        device=device
    )
    
    model.to(device)
    logger.info(f"Modèle créé: {model.count_parameters()} paramètres")
    
    # Callbacks
    callbacks = [
        ModelCheckpointCallback(
            checkpoint_dir=str(config.models_path),
            monitor='g_loss',
            save_freq=config.save_interval
        ),
        ImageSaver(
            save_dir=str(config.logs_path / "generated_images"),
            save_freq=10,
            num_samples=16
        ),
        MetricsLogger(
            log_file=str(config.logs_path / "metrics.json")
        ),
        LossPlotter(
            save_dir=str(config.logs_path)
        )
    ]
    
    if args.early_stopping:
        callbacks.append(
            EarlyStopping(
                patience=args.patience,
                min_delta=0.001
            )
        )
    
    # Optimizers
    generator_optimizer = torch.optim.Adam(
        model.generator.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2)
    )
    
    discriminator_optimizer = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2)
    )
    
    # Trainer
    trainer = DCGANTrainer(
        model=model,
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        device=device
    )
    
    # Ajouter les callbacks
    for callback in callbacks:
        trainer.add_callback(callback)

    # Entraînement
    logger.info(f"Début de l'entraînement pour {config.epochs} époques...")

    try:
        trainer.fit(train_dataloader=dataloader, epochs=config.epochs)
        logger.info("Entraînement terminé avec succès!")
        
        # Sauvegarder le modèle final
        final_model_path = config.models_path / "dcgan_final.pth"
        model.save_model(str(final_model_path))
        logger.info(f"Modèle final sauvegardé: {final_model_path}")
        
    except KeyboardInterrupt:
        logger.warning("Entraînement interrompu par l'utilisateur")
        
        # Sauvegarder le modèle actuel
        interrupted_model_path = config.models_path / "dcgan_interrupted.pth"
        model.save_model(str(interrupted_model_path))
        logger.info(f"Modèle interrompu sauvegardé: {interrupted_model_path}")
    
    except Exception as e:
        logger.error(f"Erreur pendant l'entraînement: {e}")
        raise


def train_cyclegan(config: Settings, args):
    """Entraîne un modèle CycleGAN.
    
    Args:
        config: Configuration
        args: Arguments de ligne de commande
    """
    logger.info("Entraînement CycleGAN...")
    
    # Device
    device = get_device()
    logger.info(f"Device utilisé: {device}")
    
    # Seed
    if args.seed:
        set_random_seed(args.seed)
        logger.info(f"Seed défini: {args.seed}")
    
    # Datasets (A et B)
    # Pour CycleGAN, nous aurions besoin de deux domaines
    # Ici, nous utilisons le même dataset pour la démonstration
    dataset_A = ArtDataset(
        data_dir=config.dataset_path,
        artists_csv=config.artists_csv_path
    )
    
    dataset_B = dataset_A  # Même dataset pour la démo
    
    dataloader_A = create_dataloader(
        dataset_A,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers
    )
    
    dataloader_B = create_dataloader(
        dataset_B,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers
    )
    
    logger.info(f"Datasets chargés: A={len(dataset_A)}, B={len(dataset_B)}")
    
    # Modèle
    model = CycleGAN(
        input_channels=3,
        output_channels=3,
        num_residual_blocks=9
    )
    
    model.to(device)
    logger.info(f"Modèle créé: {model.count_parameters()} paramètres")
    
    # Callbacks
    callbacks = [
        ModelCheckpointCallback(
            checkpoint_dir=str(config.models_path),
            monitor='g_loss',
            save_freq=config.save_interval
        ),
        ImageSaver(
            save_dir=str(config.logs_path / "generated_images"),
            save_freq=10,
            num_samples=8
        ),
        MetricsLogger(
            log_file=str(config.logs_path / "metrics.json")
        ),
        LossPlotter(
            save_dir=str(config.logs_path)
        )
    ]
    
    if args.early_stopping:
        callbacks.append(
            EarlyStopping(
                patience=args.patience,
                min_delta=0.001
            )
        )
    
    # Trainer
    trainer = CycleGANTrainer(
        model=model,
        dataloader_A=dataloader_A,
        dataloader_B=dataloader_B,
        device=device,
        learning_rate=config.learning_rate,
        beta1=config.beta1,
        beta2=config.beta2,
        callbacks=callbacks
    )
    
    # Entraînement
    logger.info(f"Début de l'entraînement pour {config.epochs} époques...")
    
    try:
        trainer.train(epochs=config.epochs)
        logger.info("Entraînement terminé avec succès!")
        
        # Sauvegarder le modèle final
        final_model_path = config.models_path / "cyclegan_final.pth"
        model.save_model(str(final_model_path))
        logger.info(f"Modèle final sauvegardé: {final_model_path}")
        
    except KeyboardInterrupt:
        logger.warning("Entraînement interrompu par l'utilisateur")
        
        # Sauvegarder le modèle actuel
        interrupted_model_path = config.models_path / "cyclegan_interrupted.pth"
        model.save_model(str(interrupted_model_path))
        logger.info(f"Modèle interrompu sauvegardé: {interrupted_model_path}")
    
    except Exception as e:
        logger.error(f"Erreur pendant l'entraînement: {e}")
        raise


def main():
    """Fonction principale."""
    parser = argparse.ArgumentParser(description="Entraînement des modèles GAN")
    
    # Arguments principaux
    parser.add_argument(
        "--model",
        type=str,
        choices=["dcgan", "cyclegan"],
        default="dcgan",
        help="Type de modèle à entraîner"
    )
    
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyser le dataset avant l'entraînement"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        help="Nombre d'époques (override config)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Taille du batch (override config)"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Taux d'apprentissage (override config)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        help="Graine aléatoire"
    )
    
    parser.add_argument(
        "--early-stopping",
        action="store_true",
        help="Activer l'arrêt précoce"
    )
    
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Patience pour l'arrêt précoce"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Niveau de logging"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Chemin vers un fichier de configuration personnalisé"
    )
    
    args = parser.parse_args()
    
    # Configuration du logging
    setup_logging(args.log_level)
    
    # Charger la configuration
    if args.config:
        # Charger depuis un fichier personnalisé
        logger.info(f"Chargement de la configuration depuis: {args.config}")
        # TODO: Implémenter le chargement depuis fichier
        config = Settings()
    else:
        config = Settings()
    
    # Override des paramètres
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    
    logger.info(f"Configuration chargée: {config.model_dump()}")
    
    # Vérifier que le dataset existe
    if not config.dataset_path.exists():
        logger.error(f"Dataset non trouvé: {config.dataset_path}")
        sys.exit(1)
    
    # Créer les répertoires nécessaires
    config.models_path.mkdir(parents=True, exist_ok=True)
    config.logs_path.mkdir(parents=True, exist_ok=True)
    
    # Analyser le dataset si demandé
    if args.analyze:
        try:
            analyze_dataset(config)
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse: {e}")
            if args.log_level == "DEBUG":
                raise
    
    # Entraînement
    try:
        if args.model == "dcgan":
            train_dcgan(config, args)
        elif args.model == "cyclegan":
            train_cyclegan(config, args)
        else:
            logger.error(f"Modèle non supporté: {args.model}")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Erreur fatale: {e}")
        if args.log_level == "DEBUG":
            raise
        sys.exit(1)
    
    logger.info("Script terminé avec succès!")


if __name__ == "__main__":
    main()