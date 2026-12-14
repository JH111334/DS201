"""Gọi trực tiếp từ Python."""
from typing import Any, Callable
import base64
from pathlib import Path
from culture_ui.live import Engine, respond

def direct(engine: Any) -> Callable[..., dict]:
    """Tạo hàm Python thay thế khi trình duyệt không hiển thị widget."""
    from culture_ui.live import LIMIT, respond

    def ask(image: bytes | str | Path, question: str, mode: str = "closed", *, rrf: bool = False) -> dict:
        """Hỏi bằng byte ảnh hoặc đường dẫn tới tệp có sẵn trong kernel."""
        if isinstance(image, bytes):
            raw = image
        else:
            with Path(image).open("rb") as stream:
                raw = stream.read(LIMIT + 1)
        if not 0 < len(raw) <= LIMIT:
            raise ValueError("Hãy chọn ảnh có dung lượng tối đa 12 MB.")
        blob = "data:application/octet-stream;base64," + base64.b64encode(raw).decode("ascii")
        return respond(engine, {"mode": mode, "question": question, "image": blob, "rrf": rrf})

    return ask
