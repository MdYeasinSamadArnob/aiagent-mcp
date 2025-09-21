@echo off
REM Run Official Elasticsearch MCP Server in Docker
REM This connects to your existing Elasticsearch instance at 10.11.200.109

echo Starting Elasticsearch MCP Server...

docker run -d ^
  --name elasticsearch-mcp-server ^
  --restart unless-stopped ^
  -p 9999:8080 ^
  -e ELASTICSEARCH_URL="https://elastic:123456@10.11.200.109:9200" ^
  -e ELASTICSEARCH_VERIFY_CERTS=false ^
  -e ELASTICSEARCH_SSL_SHOW_WARN=false ^
  -e RUST_LOG=info ^
  modelcontextprotocol/elasticsearch-mcp-server:latest

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ✅ Elasticsearch MCP Server started successfully on port 9999
    echo.
    echo 📋 Useful commands:
    echo   Health check: curl http://localhost:9999/ping
    echo   View logs:    docker logs -f elasticsearch-mcp-server
    echo   Stop server:  docker stop elasticsearch-mcp-server
    echo   Remove:       docker rm elasticsearch-mcp-server
    echo.
    echo 🔗 MCP Server URL: http://localhost:9999
) else (
    echo ❌ Failed to start MCP Server
    echo Check if Docker is running and port 9999 is available
)

pause