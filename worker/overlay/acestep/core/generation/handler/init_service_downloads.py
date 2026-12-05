"""Download and precheck helpers for service initialization."""

from pathlib import Path
from typing import Optional, Tuple

from loguru import logger

from acestep.model_downloader import (
    DEFAULT_VAE_VARIANT,
    check_main_model_exists,
    check_model_exists,
    check_vae_exists,
    ensure_dit_model,
    ensure_main_model,
    ensure_vae_model,
)


class InitServiceDownloadsMixin:
    """Helpers that validate and fetch required model checkpoints."""

    def _ensure_models_present(
        self,
        *,
        checkpoint_path: Path,
        config_path: str,
        prefer_source: Optional[str],
        vae_variant: Optional[str] = None,
        skip_vae_check: bool = False,
        skip_text_encoder_check: bool = False,
    ) -> Optional[Tuple[str, bool]]:
        """Ensure required checkpoint assets exist locally, downloading when missing.

        When an explicit non-legacy DiT checkpoint (e.g. ``acestep-v15-xl-*``) plus
        ``Qwen3-Embedding-0.6B`` and the selected VAE already exist locally (or are
        supplied as already-loaded shared components), skip checking/downloading the
        unused legacy 2B ``acestep-v15-turbo`` bundle.
        """
        selected_vae_ready = (
            True
            if skip_vae_check
            else (
                check_vae_exists(vae_variant, checkpoint_path)
                if (vae_variant and vae_variant != DEFAULT_VAE_VARIANT)
                else check_model_exists("vae", checkpoint_path)
            )
        )
        text_encoder_ready = (
            True
            if skip_text_encoder_check
            else check_model_exists("Qwen3-Embedding-0.6B", checkpoint_path)
        )
        shared_ready = (
            bool(config_path)
            and config_path != "acestep-v15-turbo"
            and check_model_exists(config_path, checkpoint_path)
            and text_encoder_ready
            and selected_vae_ready
        )
        if not shared_ready and not check_main_model_exists(checkpoint_path):
            logger.info("[initialize_service] Main model not found, starting auto-download...")
            success, msg = ensure_main_model(checkpoint_path, prefer_source=prefer_source)
            if not success:
                return f"ERROR: Failed to download main model: {msg}", False
            logger.info(f"[initialize_service] {msg}")

        if config_path == "":
            logger.warning(
                "[initialize_service] Empty config_path; pass None to use the default model."
            )

        if not check_model_exists(config_path, checkpoint_path):
            logger.info(f"[initialize_service] DiT model '{config_path}' not found, starting auto-download...")
            success, msg = ensure_dit_model(config_path, checkpoint_path, prefer_source=prefer_source)
            if not success:
                return f"ERROR: Failed to download DiT model '{config_path}': {msg}", False
            logger.info(f"[initialize_service] {msg}")

        if not skip_vae_check and vae_variant and vae_variant != DEFAULT_VAE_VARIANT:
            if not check_vae_exists(vae_variant, checkpoint_path):
                logger.info(
                    f"[initialize_service] VAE variant '{vae_variant}' not found, starting auto-download..."
                )
                success, msg = ensure_vae_model(
                    vae_variant, checkpoint_path, prefer_source=prefer_source
                )
                if not success:
                    return f"ERROR: Failed to download VAE variant '{vae_variant}': {msg}", False
                logger.info(f"[initialize_service] {msg}")

        return None

    @staticmethod
    def _sync_model_code_if_needed(config_path: str, checkpoint_path: Path) -> None:
        """Sync model-side python files when checkpoint code metadata diverges."""
        from acestep.model_downloader import _check_code_mismatch, _sync_model_code_files

        mismatched = _check_code_mismatch(config_path, checkpoint_path)
        if mismatched:
            logger.warning(
                f"[initialize_service] Model code mismatch detected for '{config_path}': "
                f"{mismatched}. Auto-syncing from acestep/models/..."
            )
            _sync_model_code_files(config_path, checkpoint_path)
            logger.info("[initialize_service] Model code files synced successfully.")
