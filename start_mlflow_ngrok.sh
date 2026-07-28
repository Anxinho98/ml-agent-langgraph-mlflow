#!/bin/bash
# start_mlflow_ngrok.sh
# Levanta MLflow + ngrok y configura automáticamente los allowed-hosts/CORS
# con la URL pública que ngrok genera en cada ejecución.

set -e

PORT=5000
DB_URI="sqlite:///mlflow.db"
LOG_DIR="$HOME/mlflow_ngrok_logs"
mkdir -p "$LOG_DIR"

# En Git Bash / MINGW64, `pkill`/`kill` casi nunca matan de verdad procesos
# nativos de Windows como python.exe: el proceso queda "zombie" y sigue
# escuchando en el puerto, acumulándose en cada ejecución del script.
# Esta función busca el/los PID reales que tienen el puerto abierto (vía
# netstat) y los mata con taskkill, que sí funciona de verdad en Windows.
kill_port() {
  local port="$1"
  local pids
  pids=$(netstat -ano 2>/dev/null | grep ":$port " | grep LISTENING | awk '{print $NF}' | sort -u)
  for pid in $pids; do
    echo "  Matando proceso PID $pid (puerto $port)"
    taskkill //F //PID "$pid" 2>/dev/null || true
  done
}

echo "=== 1. Deteniendo procesos previos (si los hay) ==="
kill_port "$PORT"
taskkill //F //IM ngrok.exe 2>/dev/null || true
sleep 2

echo "=== 2. Levantando MLflow (arranque inicial, solo localhost) ==="
mlflow server \
  --host 0.0.0.0 \
  --port "$PORT" \
  --backend-store-uri "$DB_URI" \
  > "$LOG_DIR/mlflow.log" 2>&1 &
MLFLOW_PID=$!
echo "MLflow PID: $MLFLOW_PID"

echo "Esperando a que MLflow arranque..."
sleep 5

echo "=== 3. Levantando ngrok ==="
ngrok http "$PORT" > "$LOG_DIR/ngrok.log" 2>&1 &
NGROK_PID=$!
echo "ngrok PID: $NGROK_PID"

echo "Esperando a que ngrok genere la URL pública..."
NGROK_URL=""
for i in $(seq 1 15); do
  NGROK_URL=$(curl -s http://127.0.0.1:4040/api/tunnels \
    | grep -o '"public_url":"https://[^"]*' \
    | sed -E 's/"public_url":"//' \
    | head -n1)
  if [ -n "$NGROK_URL" ]; then
    break
  fi
  echo "  ...intento $i, aún sin URL"
  sleep 2
done

if [ -z "$NGROK_URL" ]; then
  echo "ERROR: no se pudo obtener la URL de ngrok."
  echo "Revisa el log: $LOG_DIR/ngrok.log"
  exit 1
fi

NGROK_HOST=$(echo "$NGROK_URL" | sed -E 's|https://||')
echo "URL pública de ngrok: $NGROK_URL"

echo "=== 4. Reiniciando MLflow con allowed-hosts / CORS correctos ==="
kill "$MLFLOW_PID" 2>/dev/null || true
sleep 1
kill_port "$PORT"
sleep 2

mlflow server \
  --host 0.0.0.0 \
  --port "$PORT" \
  --backend-store-uri "$DB_URI" \
  --allowed-hosts "localhost:*,127.0.0.1:*,$NGROK_HOST" \
  --cors-allowed-origins "$NGROK_URL" \
  > "$LOG_DIR/mlflow.log" 2>&1 &
MLFLOW_PID=$!

# Guardamos los PIDs para poder detenerlos después
echo "$MLFLOW_PID" > "$LOG_DIR/mlflow.pid"
echo "$NGROK_PID" > "$LOG_DIR/ngrok.pid"

echo "Esperando a que el servidor final arranque..."
sleep 3

echo "=== 5. Verificando que el túnel responde de verdad ==="
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$NGROK_URL/health" || echo "000")

if [ "$HTTP_STATUS" = "200" ]; then
  echo "OK: $NGROK_URL responde correctamente (200)."
else
  echo "AVISO: $NGROK_URL respondió con código $HTTP_STATUS (se esperaba 200)."
  echo "Puede que aún queden procesos viejos en el puerto $PORT. Revisa con:"
  echo "  netstat -ano | grep :$PORT"
  echo "y mata cualquier PID sobrante con: taskkill //F //PID <pid>"
fi

echo ""
echo "=================================================="
echo " MLflow PID: $MLFLOW_PID   |  ngrok PID: $NGROK_PID"
echo " Logs en: $LOG_DIR"
echo ""
echo " Pega esto en Colab:"
echo "   mlflow.set_tracking_uri(\"$NGROK_URL\")"
echo "=================================================="
echo ""
echo "Para detener todo luego, ejecuta:"
echo "  kill \$(cat $LOG_DIR/mlflow.pid) \$(cat $LOG_DIR/ngrok.pid)"