#!/bin/bash
# Levanta app.py (página + ciclo de 5 min) en segundo plano. Idempotente.
A="$(cd "$(dirname "$0")" && pwd)"; PUERTO=8851; mkdir -p "$A/log"
python - <<'PY' || pip install -q "scikit-learn==1.8.0" flask pyyaml pyarrow scipy
import flask, yaml, pyarrow, sklearn, scipy
PY
vivo() { python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:$PUERTO/salud.json',timeout=5)" 2>/dev/null; }
if vivo; then echo "app ya corriendo"; else
  cd "$A"; setsid nohup python "$A/app.py" --puerto $PUERTO >> "$A/log/app.log" 2>&1 < /dev/null &
  for i in $(seq 1 30); do sleep 2; vivo && break; done
  vivo && echo "app iniciada" || { echo "no respondió en 60 s"; tail -30 "$A/log/app.log"; exit 1; }
fi
python -c "import os;print('URL:', f\"{os.environ.get('SEEQ_SERVER_URL','https://angloamerican.seeq.tech').rstrip('/')}/data-lab/{os.environ.get('SEEQ_PROJECT_UUID','<PROYECTO>')}/proxy/$PUERTO/\")"
