# ============================
# MLflow + ngrok launcher
# ============================

Write-Host "🔍 Comprobando si Docker Desktop está corriendo..."

# Test Docker
docker info > $null 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Docker Desktop NO está corriendo."
    Write-Host "➡️  Abre Docker Desktop y espera a que diga 'Docker is running'."
    exit
}

Write-Host "✔ Docker está activo."

# Kill previous ngrok sessions
Write-Host "🔧 Cerrando sesiones previas de ngrok..."
taskkill /IM ngrok.exe /F > $null 2>&1

# Launch MLflow
Write-Host "🚀 Levantando MLflow en Docker..."
docker run -d --rm `
    -p 5000:5000 `
    -v C:\Users\Anxiño\mlflow:/mlflow `
    -v C:\Users\Anxiño\mlflow_artifacts:/mlflow_artifacts `
    --name mlflow_server `
    ghcr.io/mlflow/mlflow `
    mlflow server `
    --backend-store-uri /mlflow `
    --default-artifact-root /mlflow_artifacts `
    --host 0.0.0.0 `
    --port 5000

Write-Host "✔ MLflow levantado."

Start-Sleep -Seconds 3

# Launch ngrok
Write-Host "🌐 Abriendo túnel ngrok..."
Start-Process -NoNewWindow -FilePath "ngrok.exe" -ArgumentList "http 5000"

Write-Host "⏳ Esperando a que ngrok genere la URL..."
Start-Sleep -Seconds 3

# Query ngrok API to get the public URL
try {
    $tunnels = Invoke-WebRequest -Uri "http://127.0.0.1:4040/api/tunnels" | ConvertFrom-Json
    $public_url = $tunnels.tunnels.public_url
    Write-Host "======================================="
    Write-Host "🌍 URL pública para Colab:"
    Write-Host "👉 $public_url"
    Write-Host "======================================="
} catch {
    Write-Host "❌ No se pudo obtener la URL de ngrok."
    Write-Host "Abre http://127.0.0.1:4040 en tu navegador para verla."
}
