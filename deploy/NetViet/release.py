"""Chuẩn bị, dựng và triển khai Nét Việt từ gói bàn giao."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "ds201netviet"
INPUTS = json.loads((ROOT / "inputs.json").read_bytes())


def sha(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify() -> None:
    """Chặn thiếu dữ liệu, sai mã băm và tệp thừa trong thư mục tải lên."""
    for line in (ROOT / "files.sha256").read_text("utf8").splitlines():
        digest, name = line.split("  ", 1)
        if sha(ROOT / name) != digest:
            raise ValueError(name)
    archive = ROOT.parent / "NetViet-Inputs.zip"
    if not archive.is_file():
        archive = ROOT / "NetViet-Inputs.zip"
    if sha(archive) != INPUTS[archive.name]:
        raise ValueError("Sai SHA-256 của gói đầu vào")
    folder = ROOT / "inputs"
    folder.mkdir(exist_ok=True)
    expected = {k:v for k,v in INPUTS.items() if k != archive.name}
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted("inputs/" + k for k in expected):
            raise ValueError("Sai danh sách đầu vào")
        for name, digest in expected.items():
            file = folder / name
            if file.is_symlink():
                raise ValueError(name)
            if not file.exists() or sha(file) != digest:
                with z.open("inputs/" + name) as src, file.open("wb") as out:
                    shutil.copyfileobj(src, out, length=4*1024**2)
                if sha(file) != digest:
                    raise ValueError(name)
    if {p.name for p in folder.iterdir()} != set(expected):
        raise ValueError("Thư mục inputs có tệp thừa")
    for root in ("source", "model-build"):
        allowed = {line.split("  ",1)[1] for line in (ROOT/"files.sha256").read_text("utf8").splitlines()}
        for path in (ROOT/root).rglob("*"):
            if path.is_symlink() or (path.is_file() and path.relative_to(ROOT).as_posix() not in allowed):
                raise ValueError("Tệp ngoài danh mục " + path.name)
    sys.path[:0] = [str(ROOT / x) for x in ("source", "source/src", "source/scripts")]
    os.environ["NEPVIET_SAMPLES"] = str(ROOT/"public")
    from culture_ui.web import page
    if page(True) != gzip.decompress((ROOT/"index.html.gz").read_bytes()):
        raise ValueError("Giao diện khác bản đã duyệt")
    env = os.environ | {"PYTHONPATH": os.pathsep.join(sys.path[:3])}
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "source/culture_ui"],
                   env=env, check=True, timeout=120)
    print("Đã xác minh mã, giao diện và dữ liệu.", flush=True)


def stage() -> None:
    """Dựng đầu vào, mô hình, chỉ mục và đồ thị trên CPU Modal."""
    import modal
    from build_image import image
    app = modal.App(NAME)
    with modal.enable_output(), app.run():
        runtime = image.build(app).object_id
    template = (ROOT / "host.py.in").read_text("utf8")
    (ROOT / "serve.py").write_text(template.replace("__BUILT_IMAGE__",runtime), encoding="utf8")


def deploy() -> None:
    """Chỉ mở điểm truy cập sau khi có image và ngân sách."""
    import modal
    if not (ROOT / "serve.py").exists():
        raise ValueError("Cần chạy stage trước")
    quota = modal.Dict.from_name(NAME+"-demo-quota-v1", create_if_missing=True)
    if quota.put("initialized", True, skip_if_exists=True):
        quota.put("seconds", 1450, skip_if_exists=True)
    subprocess.run([sys.executable, "-m", "modal", "deploy", "serve.py"],check=True,timeout=1200)


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check","stage","deploy","all"])
    action = parser.parse_args().action
    verify()
    if action in ("stage","all"):
        stage()
    if action in ("deploy","all"):
        deploy()
