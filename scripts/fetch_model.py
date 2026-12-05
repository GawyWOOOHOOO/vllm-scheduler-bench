#!/usr/bin/env python3
"""Download the public pinned snapshot into this project; no global cache."""
import hashlib
import json
from pathlib import Path
import urllib.request

root=Path(__file__).resolve().parents[1]
c=json.loads((root/'configs/experiment.json').read_text())
target=root/'models'/c['model_revision']
target.mkdir(parents=True,exist_ok=True)
files=['config.json','generation_config.json','merges.txt','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json','LICENSE']
hashes={}
for name in files:
    path=target/name
    if not path.exists():
        url=f'https://huggingface.co/{c["model"]}/resolve/{c["model_revision"]}/{name}'
        print('Downloading',name,flush=True)
        with urllib.request.urlopen(url,timeout=180) as response,open(path.with_suffix(path.suffix+'.part'),'wb') as out:
            while data:=response.read(4*1024*1024):out.write(data)
        path.with_suffix(path.suffix+'.part').rename(path)
    h=hashlib.sha256()
    with path.open('rb') as inp:
        while data:=inp.read(4*1024*1024):h.update(data)
    hashes[name]=h.hexdigest()
(target/'snapshot-sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
print(target)
