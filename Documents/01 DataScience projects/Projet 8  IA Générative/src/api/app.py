"""Application FastAPI principale pour l'API GAN."""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from contextlib import asynccontextmanager
import uvicorn
from pathlib import Path
from loguru import logger
import torch
from typing import Dict, Any
import os

try:
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    SENTRY_AVAILABLE = True
except ImportError:
    SENTRY_AVAILABLE = False
    logger.warning("Sentry non disponible")

from .routes import router
from .models import ModelManager
from ..config import Settings

# Configuration globale
settings = Settings()

# Manager de modèles global
model_manager = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestionnaire de cycle de vie de l'application."""
    global model_manager
    
    # Startup
    logger.info("Démarrage de l'API GAN")
    
    # Initialiser Sentry si disponible
    if SENTRY_AVAILABLE and settings.sentry_dsn:
        sentry_sdk.init(
            dsn=settings.sentry_dsn,
            integrations=[FastApiIntegration()],
            traces_sample_rate=0.1,
        )
        logger.info("Sentry initialisé")
    
    # Initialiser le manager de modèles
    try:
        model_manager = ModelManager(
            models_dir=settings.models_path,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        await model_manager.load_available_models()
        logger.info(f"Manager de modèles initialisé avec {len(model_manager.loaded_models)} modèles")
    except Exception as e:
        logger.error(f"Erreur lors de l'initialisation du manager: {e}")
        model_manager = None
    
    yield
    
    # Shutdown
    logger.info("Arrêt de l'API GAN")
    if model_manager:
        model_manager.cleanup()


def create_app() -> FastAPI:
    """Crée et configure l'application FastAPI.
    
    Returns:
        Application FastAPI configurée
    """
    app = FastAPI(
        title="GAN Art Generator API",
        description="API pour la génération d'art avec des modèles GAN",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Middleware CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # En production, spécifier les domaines autorisés
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Middleware de compression
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    
    # Routes API
    app.include_router(router, prefix="/api/v1")
    
    # Servir les fichiers statiques
    static_dir = Path("static")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    
    # Route racine
    @app.get("/", response_class=HTMLResponse)
    async def root():
        """Page d'accueil de l'API."""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>GAN Art Generator API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .container { max-width: 800px; margin: 0 auto; }
                .header { text-align: center; margin-bottom: 40px; }
                .section { margin: 20px 0; }
                .endpoint { background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }
                .method { font-weight: bold; color: #007bff; }
                a { color: #007bff; text-decoration: none; }
                a:hover { text-decoration: underline; }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🎨 GAN Art Generator API</h1>
                    <p>API pour la génération d'art avec des modèles GAN</p>
                </div>
                
                <div class="section">
                    <h2>📚 Documentation</h2>
                    <p>
                        <a href="/docs" target="_blank">Documentation Interactive (Swagger)</a> |
                        <a href="/redoc" target="_blank">Documentation ReDoc</a>
                    </p>
                </div>
                
                <div class="section">
                    <h2>🚀 Endpoints Principaux</h2>
                    
                    <div class="endpoint">
                        <span class="method">GET</span> /api/v1/health
                        <br>Vérifier l'état de l'API
                    </div>
                    
                    <div class="endpoint">
                        <span class="method">GET</span> /api/v1/models
                        <br>Lister les modèles disponibles
                    </div>
                    
                    <div class="endpoint">
                        <span class="method">POST</span> /api/v1/generate
                        <br>Générer des images avec un modèle GAN
                    </div>
                    
                    <div class="endpoint">
                        <span class="method">POST</span> /api/v1/interpolate
                        <br>Interpoler entre deux points dans l'espace latent
                    </div>
                    
                    <div class="endpoint">
                        <span class="method">GET</span> /api/v1/models/{model_name}/info
                        <br>Obtenir des informations sur un modèle
                    </div>
                </div>
                
                <div class="section">
                    <h2>💡 Exemple d'utilisation</h2>
                    <pre style="background: #f8f9fa; padding: 15px; border-radius: 5px; overflow-x: auto;">
# Générer une image
curl -X POST "http://localhost:8000/api/v1/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "model_name": "dcgan",
       "num_images": 1,
       "seed": 42
     }'
                    </pre>
                </div>
                
                <div class="section">
                    <h2>ℹ️ Informations</h2>
                    <p>
                        <strong>Version:</strong> 1.0.0<br>
                        <strong>Framework:</strong> FastAPI<br>
                        <strong>Modèles:</strong> DCGAN, CycleGAN<br>
                    </p>
                </div>
            </div>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content)
    
    # Route de santé
    @app.get("/health")
    async def health_check():
        """Vérification de l'état de l'API."""
        return {
            "status": "healthy",
            "models_loaded": len(model_manager.loaded_models) if model_manager else 0,
            "gpu_available": torch.cuda.is_available(),
            "version": "1.0.0"
        }
    
    # Gestionnaire d'erreurs global
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error(f"Erreur non gérée: {exc}")
        return HTTPException(
            status_code=500,
            detail="Erreur interne du serveur"
        )
    
    return app


# Créer l'instance de l'application
app = create_app()


def get_model_manager() -> ModelManager:
    """Dépendance pour obtenir le manager de modèles.
    
    Returns:
        Manager de modèles
    
    Raises:
        HTTPException: Si le manager n'est pas disponible
    """
    if model_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Manager de modèles non disponible"
        )
    return model_manager


def run_server(host: str = "0.0.0.0", 
               port: int = 8000, 
               reload: bool = False,
               workers: int = 1):
    """Lance le serveur API.
    
    Args:
        host: Adresse d'écoute
        port: Port d'écoute
        reload: Mode rechargement automatique
        workers: Nombre de workers
    """
    logger.info(f"Démarrage du serveur sur {host}:{port}")
    
    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level="info"
    )


if __name__ == "__main__":
    # Configuration depuis les variables d'environnement
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    reload = os.getenv("API_RELOAD", "false").lower() == "true"
    workers = int(os.getenv("API_WORKERS", "1"))
    
    run_server(host=host, port=port, reload=reload, workers=workers)