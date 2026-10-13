"""Giữ generation đóng đến khi có data/model/resource contract."""


def require_generation_disabled(config: dict[str, object]) -> None:
    """Fail-closed khi scaffold bị bật inference hoặc training."""
    for key in ("inference_enabled", "training_enabled", "dataset_download_enabled", "model_download_enabled"):
        if config.get(key) is not False:
            raise ValueError("Scaffold chưa cho phép generation, training hoặc download")
