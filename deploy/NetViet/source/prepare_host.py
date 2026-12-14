"""Xác minh và ráp đầu vào chỉ đọc khi tạo image Modal."""
from pathlib import Path
import sys
import json
import zipfile
import subprocess
import os
from culture_ui import mounts as m
from culture_ui.viqm import PINS,BLIP
from culture_ui.generator import _snapshot
from ds201_temporal_learning.ServiceAdapters.pangea_continuation import native_modules
from culture_ui.retrieval import Retriever

root=Path('/models')
a=Path('/inputs')
m._checked(a/'data.zip','6a302b8578f3917c4deb876dce48461c3403ae2d1db0e9c80af171196ad7d769')
with zipfile.ZipFile(a/'data.zip') as z:
    z.extractall(root)
m._metadata(a,root)
_, backend, _ = native_modules()
backend.setup_source(root / "llava-source")
m._link(a,root/'viqm')
for name,sha in PINS.items():
    m._checked(a/name,sha)
for name,sha in m.ADAPTERS.items():
    m._checked(root/name/'adapter_model.safetensors',sha)
    m._checked(root/name/'adapter_config.json',m.CONFIG)
for kind in ('base','vision'):
    inventory=Path('/build')/(kind+'-inventory.json')
    m._link(inventory,root/inventory.name)

m._link(root/'graphdata/canonical/corpus_wiki1421.jsonl',root/'corpus-wiki1421.jsonl')
m._link(a/'jina.npy',root/'corpus-vectors.npy')
m._link(root/'jina'/m.JINA/'model.safetensors',root/'encoder'/m.JINA/'model.safetensors')
pins=json.loads((root/'DEV_A96-preflight-input.json').read_bytes())
m._checked(root/'corpus-vectors.npy',pins['index_sha256'])
m._checked(root/'corpus-wiki1421.jsonl',pins['corpus_sha256'])
print('assets ok',flush=True)
env=os.environ.copy()
env['PYTHONPATH']='/models/transformers451:/models/native:'+env['PYTHONPATH']
subprocess.run([sys.executable,'-c',"""
import transformers,torch,vcvqa_core
from transformers import Blip2ForImageTextRetrieval
assert transformers.__version__=='4.51.3'
from pathlib import Path
import numpy as np
a=Path('/inputs')
w=torch.load(a/'weights.pt',map_location='meta',weights_only=True)
print('q3',len(w),np.load(a/'q3.npy',mmap_mode='r').shape)
"""],env=env,check=True)
import torch,peft,transformers
print(torch.__version__,peft.__version__,transformers.__version__)
import run_wiki1421_stage2
print("stage2 ok",flush=True)
for kind in ('base','vision'):
    inventory=Path('/build')/(kind+'-inventory.json')
    _snapshot(root,kind,json.loads(inventory.read_bytes())['revision'])

import prepare_pangea_h1_evidence as h1
corpus = h1._jsonl(root / "corpus-wiki1421.jsonl")
spec = h1._json(root / "protocol.json")
h1._check_row_map(corpus, h1._json(root / "row_map.json"), spec)
h1._check_filter(corpus, h1._json(root / "filter_receipt.json"), spec, pins)
h1._check_hf_cache(root / "hub", pins["hf_dependencies"])
