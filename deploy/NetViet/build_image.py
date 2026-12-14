from pathlib import Path
import modal

HERE=Path(__file__).resolve().parent

image=(modal.Image.debian_slim(python_version="3.13")
       .apt_install("git","curl","libgomp1")
       .add_local_dir(HERE/"model-build","/build",copy=True)
       .run_commands("python /build/stage.py")
       .pip_install("torch==2.11.0+cu130","torchvision==0.26.0+cu130",extra_index_url="https://download.pytorch.org/whl/cu130")
       .pip_install("transformers==4.57.6","peft==0.17.1","accelerate==1.12.0","huggingface_hub==0.36.2","pillow==11.3.0","numpy==2.3.5","scikit-learn==1.10.0","pyvi==0.1.1","timm==1.0.31","ftfy==6.3.1","einops==0.8.2","sentencepiece==0.2.3","protobuf==6.31.1","scipy==1.18.1","fastapi==0.168.0","packaging==26.4","safetensors==0.8.0","tokenizers==0.22.2","python-crfsuite==0.9.12","sklearn-crfsuite==0.5.0","requests==2.34.2","psutil==7.2.2")
       .run_commands("python -m pip install --no-deps --target /models/transformers451 transformers==4.51.3 tokenizers==0.21.4")
       .add_local_dir(HERE/"inputs","/inputs",copy=True)
       .add_local_dir(HERE/"source","/service",copy=True)
       .env({"PYTHONPATH":"/service:/service/src:/service/scripts","USE_TF":"0","USE_FLAX":"0",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false",
             "PYTHONDONTWRITEBYTECODE":"1"})
       .run_commands("python /service/prepare_host.py",
                     "PYTHONPATH=/models/transformers451:$PYTHONPATH python /service/culture_ui/bm25_cache.py",
                     "python /service/culture_ui/graph_cache.py"))
