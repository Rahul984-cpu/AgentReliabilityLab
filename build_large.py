import base64, json, zlib
from pathlib import Path
paths = ['common.py','simlab/__init__.py','simlab/env.py','simlab/database.py','simlab/tools.py','simlab/schema.sql','simlab/profiles.yaml','simlab/runner.py','verifier/__init__.py','verifier/checks.py','posttrain/__init__.py','posttrain/freeform.py']
from posttrain.review_batch import pack
pack()
paths += ["posttrain/review_batch.py","runs/blind.json","runs/review.jsonl"]
files = {p:Path(p).read_text(encoding='utf-8-sig') for p in paths}
blob = base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
code = '''import torch, subprocess, sys, json, base64, zlib, shutil
from pathlib import Path
from google.colab import files,runtime
try:
    assert torch.cuda.is_available(), "Select GPU"
    print(torch.cuda.get_device_name())
    subprocess.check_call([sys.executable,"-m","pip","install","-q","transformers==4.57.6","peft==0.18.1","bitsandbytes>=0.46","accelerate>=1.4"])
    for p,s in json.loads(zlib.decompress(base64.b64decode("BLOB"))).items():
        Path(p).parent.mkdir(exist_ok=True)
        Path(p).write_text(s)
    from posttrain.freeform import train
    train("Qwen/Qwen3-4B","trial4b",annotate=True)
    import zipfile
    with zipfile.ZipFile("simlab4b.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for path in Path("trial4b").rglob("*"):
            if path.is_file() and (path.parent.name in ("trial4b","rl-5","sft-60")):
                archive.write(path,path.relative_to("trial4b"))
    files.download("simlab4b.zip")
finally:
    print("Runtime will disconnect in 120 seconds")
    import time
    time.sleep(120)
    runtime.unassign()
'''.replace('BLOB',blob)
compile(code,'colab','exec')
cell = dict(cell_type='code',metadata={},source=code.splitlines(True),outputs=[],execution_count=None)
Path("SimLab4B.ipynb").write_text(json.dumps(dict(nbformat=4,nbformat_minor=0,
    metadata=dict(accelerator="GPU",kernelspec=dict(name="python3",display_name="Python 3")),cells=[cell])))

