"""Write out the files embedded in a paper-8 Kaggle kernel (its FILES dict of base64 blobs), e.g. zoo_ref.py, gvox/, train_m1.py.
  python extract_kernel_files.py kaggle_c5/c5d/kernel.py OUTDIR"""
import ast, base64, os, sys
src = open(sys.argv[1], encoding="utf-8").read(); out = sys.argv[2]
for node in ast.walk(ast.parse(src)):
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FILES" for t in node.targets):
        files = ast.literal_eval(node.value); break
else:
    sys.exit("no FILES dict found")
for path, blob in files.items():
    dst = os.path.join(out, path); os.makedirs(os.path.dirname(dst) or out, exist_ok=True)
    data = base64.b64decode(blob) if isinstance(blob, str) else blob
    open(dst, "wb").write(data if isinstance(data, bytes) else data.encode()); print(path, len(data))
