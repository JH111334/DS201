"""Chuẩn bị mô hình đúng revision khi dựng image CPU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

def fetch(args: tuple) -> None:
    url, path, expected = args
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl","-fsSL","--retry","3","--connect-timeout","20","--max-time","660", "-o",str(path),url],check=True, timeout=840)
    if len(expected)==40:
        data=path.read_bytes()
        digest=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    else:
        with path.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=expected:
        raise ValueError(path.name)
    print(path.name,flush=True)

jobs=[]
for key in ["base","vision","jina","blip"]:
    f=Path("/build")/(key+"-inventory.json")
    info=json.loads(f.read_bytes())
    target=Path("/models")/key/info["revision"]
    for name,digest in info["files"].items():
        jobs.append(("https://huggingface.co/"+info["repo"]+"/resolve/"+info["revision"]+"/"+name,target/name,digest))
with ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch,jobs))
