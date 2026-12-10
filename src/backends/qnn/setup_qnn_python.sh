#!/bin/bash
set -e

QAIRT_VERSION="${QAIRT_VERSION:-2.53.0.261127}"
VENV_DIR="${VENV_DIR:-/opt/venv-qairt253}"

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv "$VENV_DIR" --python 3.12 --seed
source "$VENV_DIR/bin/activate"

python "/opt/qairt/${QAIRT_VERSION}/bin/check-python-dependency"
uv pip install "numpy==1.26.4" "datasets<3.6" "pyarrow<19" torch aimet-torch transformers peft tqdm accelerate onnx onnx_graphsurgeon onnxruntime onnxscript protobuf
uv cache clean

python -c "import numpy, torch, onnx, onnx_graphsurgeon, onnxruntime, onnxscript, aimet_torch; print('numpy:', numpy.__version__, 'torch:', torch.__version__, 'aimet:', aimet_torch.__version__, 'onnx:', onnx.__version__, 'ort:', onnxruntime.__version__)"
python "/opt/qairt/${QAIRT_VERSION}/bin/check-python-dependency" -n

echo "[OK] Python 3.12 + QAIRT ${QAIRT_VERSION} + PyTorch/AIMET installed in ${VENV_DIR}"
