"""Phục vụ Nét Việt trên loopback hoặc đóng gói giao diện cho Jupyter."""

import argparse
import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from culture_ui.live import Engine, STATIC, LIMIT, respond

SAMPLES = [
    (10062, "Phố cổ Hội An", "Vì sao phố cổ Hội An nổi tiếng với những chiếc đèn lồng?"),
    (16745, "Ruộng bậc thang Sa Pa", "Người dân làm ruộng theo bậc thang để làm gì?"),
    (10120, "Bánh xèo", "Món ăn này thường được ăn kèm với những loại rau nào?"),
    (1488, "Nghề làm hương", "Những bó hương trong ảnh được làm như thế nào?"),
    (14303, "Kinh thành Huế", "Kiến trúc trong ảnh có những đặc điểm gì?"),
    (12963, "Vịnh Hạ Long", "Địa hình nơi đây có gì đặc biệt?"),
    (2097, "Lễ hội đua ghe Ngo", "Lễ hội này gắn với cộng đồng nào ở Việt Nam?"),
    (335, "Múa rối nước", "Điểm độc đáo của sân khấu múa rối nước là gì?"),
    (802, "Nón lá", "Chiếc nón trong ảnh thường được làm từ vật liệu gì?"),
    (502, "Tam Cốc", "Bạn thấy những đặc điểm địa hình nào trong bức ảnh?"),
    (7131, "Chợ Bến Thành", "Công trình trong ảnh nằm ở thành phố nào?"),
    (8364, "Nón bài thơ", "Vì sao loại nón này được gọi là nón bài thơ?"),
]


def uri(path: Path, mime: str) -> str:
    """Nhúng tài nguyên vào giao diện, không gọi máy chủ bên ngoài."""
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def bundle() -> dict:
    """Dùng chung giao diện và ảnh mẫu ở cả hai cách khởi chạy."""
    samples = Path(os.environ.get("NEPVIET_SAMPLES", "artifacts/nepviet/samples"))
    credit_path = samples / "credits.json"
    credits = {r["id"]: r for r in json.loads(credit_path.read_bytes())} if credit_path.exists() else {}
    fonts = []
    for path in sorted(STATIC.glob("*.woff2")):
        serif = path.name.startswith("lora")
        face = "NV Lora" if serif else "NV Be"
        weight = "400 700" if serif else path.stem.split("-")[-2]
        subset = ("U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,U+01A0-01A1,U+01AF-01B0,"
                  "U+0300-0301,U+0303-0304,U+0308-0309,U+0323,U+0329,U+1EA0-1EF9,U+20AB"
                  if "vietnamese" in path.name else "U+0100-02FF,U+1E00-1E9F" if "latin-ext" in path.name
                  else "U+0000-00FF,U+2000-206F,U+2122,U+2190-21FF,U+FEFF,U+FFFD")
        fonts.append(f'@font-face{{font-family:"{face}";font-weight:{weight};'
                     f'src:url({uri(path,"font/woff2")});unicode-range:{subset};font-display:swap;}}')
    css = (STATIC / "style.css").read_text("utf8").replace("@fonts@", "".join(fonts))
    css = css.replace("url(hoian.svg)", "url(" + uri(STATIC / "hoian.svg", "image/svg+xml") + ")")
    return dict(html=(STATIC / "index.html").read_text("utf8"), css=css,
                js=(STATIC / "app.js").read_text("utf8"), icons=json.loads((STATIC / "icons.json").read_bytes()),
                samples=[dict(id=k, title=t, question=q, credit=credits.get(k), src=uri(samples / str(k), "image/jpeg"))
                         for k, t, q in SAMPLES if not credits or k in credits])


def page(ready: bool) -> bytes:
    """Dựng trang độc lập khi chạy ngoài notebook."""
    parts = bundle()
    assets = json.dumps({k: parts[k] for k in ("icons", "samples")})
    return (f'<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>Nét Việt · Hỏi đáp văn hóa</title>'
            f'<style>body{{margin:0}}{parts["css"]}</style><body>{parts["html"]}<script>'
            'const ask=async payload=>(await fetch("/ask",{method:"POST",'
            'headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)})).json();'
            f'({parts["js"]})(document,ask,{json.dumps(ready)},{assets})</script></body></html>').encode()


def serve(engine: Engine, port: int) -> None:
    """Chỉ cung cấp trang chủ và API cùng nguồn trên máy đang chạy."""
    html = page(engine.root is not None)

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, data: bytes, mime: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                self.send_body(html, "text/html")
            elif self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            host = self.headers.get("Host")
            if (self.path != "/ask" or host not in (f"127.0.0.1:{port}", f"localhost:{port}")
                    or self.headers.get("Origin") != f"http://{host}"
                    or self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 2 * LIMIT:
                    return self.send_error(413)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    return self.send_error(400)
            except (ValueError, RecursionError):
                return self.send_error(400)
            self.send_body(json.dumps(respond(engine, payload)).encode(), "application/json")

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path)
    cli.add_argument("--port", type=int, default=8514)
    opts = cli.parse_args()
    serve(Engine(opts.root), opts.port)
