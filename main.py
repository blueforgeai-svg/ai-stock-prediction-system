"""
AI Stock Prediction System — Phase 2 Professional Trader Edition
Entry point. Initializes logging and launches the AlphaOrchestrator.
"""

import logging
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))

    file_handler = logging.FileHandler("prediction_system.log", mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    )

    root.addHandler(console)
    root.addHandler(file_handler)


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting AI Stock Prediction System — Phase 2")

    try:
        from agents.alpha_orchestrator import AlphaOrchestrator

        orchestrator = AlphaOrchestrator()
        orchestrator.run()
    except ImportError as e:
        print(f"\nMissing dependency: {e}")
        print("Run: pip install -r requirements.txt\n")
        sys.exit(1)
    except Exception as e:
        logger.exception("Fatal error")
        print(f"\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
