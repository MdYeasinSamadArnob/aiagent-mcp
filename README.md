# Elastic MCP Chat

An intelligent multi-index search application with AI-powered decision making, built with FastAPI, LangGraph, and Elasticsearch via MCP (Model Context Protocol).

## Features

- 🔍 **Intelligent Multi-Index Search**: AI-powered search across multiple Elasticsearch indices
- 🤖 **LangGraph Agent**: Sophisticated decision-making for search strategy and context retrieval
- 🚀 **FastAPI Backend**: High-performance async API with comprehensive error handling
- 💬 **Real-time Chat Interface**: WebSocket-powered chat with streaming responses
- 📊 **Monitoring & Metrics**: Built-in performance monitoring and health checks
- 🔧 **MCP Integration**: Seamless integration with Elasticsearch via Model Context Protocol
- 🎯 **Ollama Integration**: Local AI model integration for intelligent query processing

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Chat UI       │    │   FastAPI       │    │   LangGraph     │
│   (WebSocket)   │◄──►│   Backend       │◄──►│   Agent         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   MCP Client    │    │   Ollama        │
                       │   (Elasticsearch)│    │   Client        │
                       └─────────────────┘    └─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Elasticsearch cluster (accessible via MCP server)
- Ollama with a compatible model
- MCP server running for Elasticsearch

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd elastic_mcp
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Run the application**:
   ```bash
   python -m app.main
   ```

## Configuration

The application uses environment variables for configuration. Key settings:

### Elasticsearch & MCP
```env
# MCP Server Configuration
MCP_SERVER_URL=http://10.11.200.109:9999/
MCP_TIMEOUT=30

# Elasticsearch Configuration (via MCP)
ELASTICSEARCH_INDICES=index1,index2,index3
```

### Ollama Configuration
```env
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama2
OLLAMA_TIMEOUT=60
```

### Application Settings
```env
# Application Configuration
APP_HOST=0.0.0.0
APP_PORT=8000
DEBUG=true
LOG_LEVEL=INFO
ENABLE_MONITORING=true
```

## API Endpoints

### Chat Endpoints
- `POST /api/chat` - Send a chat message
- `GET /api/chat/history` - Get conversation history
- `WebSocket /api/chat/ws` - Real-time chat connection
- `GET /api/chat/stream` - Server-sent events for streaming

### Search Endpoints
- `POST /api/search` - Perform intelligent search
- `GET /api/indices` - Get available indices information

### Monitoring Endpoints
- `GET /health` - Comprehensive health check
- `GET /metrics` - Application metrics
- `GET /` - API information

## Usage Examples

### Basic Chat
```python
import httpx

async with httpx.AsyncClient() as client:
    response = await client.post(
        "http://localhost:8000/api/chat",
        json={
            "message": "Find documents about machine learning",
            "conversation_id": "conv_123"
        }
    )
    print(response.json())
```

### WebSocket Chat
```javascript
const ws = new WebSocket('ws://localhost:8000/api/chat/ws');

ws.onopen = function() {
    ws.send(JSON.stringify({
        type: 'message',
        content: 'Hello, how can I search for documents?'
    }));
};

ws.onmessage = function(event) {
    const data = JSON.parse(event.data);
    console.log('Response:', data);
};
```

### Direct Search
```python
response = await client.post(
    "http://localhost:8000/api/search",
    json={
        "query": "artificial intelligence",
        "search_type": "semantic",
        "indices": ["tech_docs", "research_papers"],
        "max_results": 10
    }
)
```

## Development

### Project Structure
```
elastic_mcp/
├── app/
│   ├── api/                 # API endpoints
│   ├── core/                # Core configuration
│   ├── middleware/          # Custom middleware
│   ├── models/              # Pydantic models
│   ├── services/            # Business logic services
│   ├── static/              # Static files (UI)
│   ├── utils/               # Utility functions
│   └── main.py              # Application entry point
├── tests/                   # Test files
├── .env                     # Environment configuration
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

### Running Tests
```bash
pytest tests/ -v --cov=app
```

### Code Quality
```bash
# Format code
black app/ tests/

# Lint code
flake8 app/ tests/

# Type checking
mypy app/
```

## Features in Detail

### Intelligent Search
The application uses LangGraph to create an intelligent agent that:
- Analyzes user queries to determine search intent
- Selects appropriate search strategies (keyword, semantic, hybrid)
- Chooses relevant indices based on query context
- Combines and ranks results from multiple sources

### Error Handling
Comprehensive error handling with:
- Custom exception hierarchy
- Detailed error responses
- Automatic retry mechanisms
- Graceful degradation

### Monitoring
Built-in monitoring includes:
- Request/response metrics
- System resource usage
- Health checks for all services
- Performance analytics

### Security
Security features:
- Input validation and sanitization
- Rate limiting
- CORS configuration
- Secure error messages

## Deployment

### Docker Deployment
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ ./app/
EXPOSE 8000

CMD ["python", "-m", "app.main"]
```

### Production Configuration
For production deployment:
1. Set `DEBUG=false`
2. Configure proper logging levels
3. Set up reverse proxy (nginx)
4. Enable monitoring and alerting
5. Configure backup strategies

## Troubleshooting

### Common Issues

1. **MCP Connection Failed**
   - Verify MCP server is running
   - Check network connectivity
   - Validate MCP server URL

2. **Ollama Not Responding**
   - Ensure Ollama service is running
   - Check model availability
   - Verify network configuration

3. **Search Errors**
   - Validate Elasticsearch indices exist
   - Check index permissions
   - Verify query syntax

### Logs
Application logs are structured and include:
- Request tracing
- Error details
- Performance metrics
- Service health status

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support and questions:
- Create an issue in the repository
- Check the documentation
- Review the troubleshooting guide