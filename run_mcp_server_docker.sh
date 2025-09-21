#!/bin/bash

# Run Official Elasticsearch MCP Server in Docker
# This connects to your existing Elasticsearch instance at 10.11.200.109

docker run -d \
  --name elasticsearch-mcp-server \
  --restart unless-stopped \
  -p 9999:8080 \
  -e ELASTICSEARCH_URL="https://elastic:123456@10.11.200.109:9200" \
  -e ELASTICSEARCH_VERIFY_CERTS=false \
  -e ELASTICSEARCH_SSL_SHOW_WARN=false \
  -e RUST_LOG=info \
  modelcontextprotocol/elasticsearch-mcp-server:latest

echo "Elasticsearch MCP Server started on port 9999"
echo "Health check: curl http://localhost:9999/ping"
echo "To view logs: docker logs -f elasticsearch-mcp-server"
echo "To stop: docker stop elasticsearch-mcp-server"
echo "To remove: docker rm elasticsearch-mcp-server"