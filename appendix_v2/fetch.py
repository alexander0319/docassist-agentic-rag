from pathlib import Path
import json,time
from huggingface_hub import snapshot_download
def cache_model(model,rev):
    t=time.perf_counter()
    snapshot_download(model,revision=rev,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'],ignore_patterns=['onnx/*','openvino/*'])
    print(model,rev,time.perf_counter()-t,flush=True)

c=json.loads(Path('configs/v2_balanced.json').read_text())
cache_model(c['model']['model_id'],c['model']['revision'])
cache_model(c['run']['embedding_model'],c['run']['embedding_revision'])
