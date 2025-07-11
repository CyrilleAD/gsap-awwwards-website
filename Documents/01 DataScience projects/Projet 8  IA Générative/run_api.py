#!/usr/bin/env python3
"""Script pour lancer l'API de génération d'images."""

import argparse
import sys
from pathlib import Path
import uvicorn
from loguru import logger

# Ajouter le répertoire src au path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import Settings
from src.api.app import create_app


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
        "logs/api_{time}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="100 MB"
    )


def main():
    """Fonction principale."""
    parser = argparse.ArgumentParser(description="API de génération d'images GAN")
    
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Adresse d'écoute"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port d'écoute"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Nombre de workers"
    )
    
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Rechargement automatique (développement)"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Niveau de logging"
    )
    
    parser.add_argument(
        "--models-dir",
        type=str,
        help="Répertoire des modèles"
    )
    
    parser.add_argument(
        "--ssl-keyfile",
        type=str,
        help="Fichier de clé SSL"
    )
    
    parser.add_argument(
        "--ssl-certfile",
        type=str,
        help="Fichier de certificat SSL"
    )
    
    args = parser.parse_args()
    
    # Configuration du logging
    setup_logging(args.log_level)
    
    # Charger la configuration
    config = Settings()
    
    # Override des paramètres
    if args.models_dir:
        config.models_path = Path(args.models_dir)
    
    # Créer les répertoires nécessaires
    config.logs_path.mkdir(parents=True, exist_ok=True)
    
    # Vérifier que le répertoire des modèles existe
    if not config.models_path.exists():
        logger.warning(f"Répertoire des modèles non trouvé: {config.models_path}")
        config.models_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Démarrage de l'API sur {args.host}:{args.port}")
    logger.info(f"Répertoire des modèles: {config.models_path}")
    
    # Créer l'application
    app = create_app()
    
    # Configuration SSL
    ssl_kwargs = {}
    if args.ssl_keyfile and args.ssl_certfile:
        ssl_kwargs = {
            "ssl_keyfile": args.ssl_keyfile,
            "ssl_certfile": args.ssl_certfile
        }
        logger.info("SSL activé")
    
    # Lancer le serveur
    try:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            workers=args.workers if not args.reload else 1,
            reload=args.reload,
            log_level=args.log_level.lower(),
            access_log=True,
            **ssl_kwargs
        )
    except KeyboardInterrupt:
        logger.info("Arrêt du serveur...")
    except Exception as e:
        logger.error(f"Erreur lors du démarrage: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()