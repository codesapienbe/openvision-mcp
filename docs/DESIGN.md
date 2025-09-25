# System Design Document: FastAPI Computer Vision Inference Server

**Project**: Robovision Backend Take-Home Assignment  
**Author**: Mustafa Yılmaz  
**Date**: September 25, 2025  
**Version**: 1.0  

## Executive Summary

This document outlines the system design for a high-performance FastAPI-based inference server optimized for computer vision tasks. The system is designed to meet Robovision's requirements for latency-optimized image processing with comprehensive statistics collection and monitoring capabilities.

## System Overview

### Purpose

The inference server provides RESTful APIs for computer vision model inference with real-time statistics tracking. It's designed as a production-ready microservice that can be easily integrated into Robovision's AI platform ecosystem.

### Key Requirements

- **Functional**: Image inference endpoint, statistics endpoint with throughput metrics
- **Non-Functional**: Sub-500ms latency, parallel request handling, Docker containerization
- **Technical**: Python ≥3.11, FastAPI, AsyncIO mandatory

## Architecture Design

### Layered Architecture Pattern

The system follows a clean layered architecture with clear separation of concerns:

```schema
┌─────────────────────────────────────┐
│         Presentation Layer          │ ← FastAPI Routers & Middleware
├─────────────────────────────────────┤
│          Service Layer             │ ← Business Logic & Orchestration
├─────────────────────────────────────┤
│         Infrastructure Layer        │ ← External Integrations & I/O
└─────────────────────────────────────┘
```

#### Presentation Layer

- **FastAPI Routers**: Handle HTTP requests/responses
- **Middleware**: CORS, logging, metrics collection, error handling
- **Pydantic Models**: Request/response validation and serialization

#### Service Layer

- **ModelService**: ML model lifecycle management and inference
- **ImageService**: Image processing and validation pipeline  
- **StatsService**: Metrics collection and aggregation

#### Infrastructure Layer

- **File I/O**: Image upload handling and temporary storage
- **Model Storage**: Pre-trained model loading and caching
- **Metrics Storage**: In-memory statistics with optional persistence

### Dependency Injection Pattern

FastAPI's dependency injection system manages shared resources:

```python
# Singleton model instance across requests
@lru_cache()
def get_model_service() -> ModelService:
    return ModelService()

# Per-request statistics tracking
def get_stats_service() -> StatsService:
    return stats_service_instance
```

## Technology Choices & Rationale

### Core Framework: FastAPI

**Decision**: FastAPI over Flask/Django REST Framework  
**Rationale**:

- Native async/await support for high concurrency
- Automatic OpenAPI documentation generation
- Built-in request/response validation via Pydantic
- High performance (comparable to Node.js/Go)
- Type hints integration for better code quality

### Asynchronous Programming: AsyncIO

**Decision**: Full async/await implementation  
**Rationale**:

- Non-blocking I/O for file uploads and processing
- Efficient handling of concurrent requests
- Better resource utilization for I/O-bound operations
- Scalability without threading complexity

### Model Framework: PyTorch/TorchVision

**Decision**: PyTorch ecosystem for computer vision  
**Rationale**:

- Rich ecosystem of pre-trained models
- Excellent performance optimization tools
- Strong community and documentation
- Easy integration with production systems

### Containerization: Docker

**Decision**: Multi-stage Docker builds  
**Rationale**:

- Consistent deployment environments
- Reduced image size through multi-stage builds
- Easy scaling and orchestration
- Isolation and security benefits

## API Design

### RESTful Endpoint Structure

#### Health Check Endpoint

```http
GET /health
Response: {
  "status": "healthy",
  "timestamp": "2025-09-25T10:00:00Z",
  "model_loaded": true,
  "uptime": "1h 23m 45s"
}
```

#### Inference Endpoint

```http
POST /predict
Content-Type: multipart/form-data
Body: {
  "file": <image_binary>,
  "confidence_threshold": 0.5
}
Response: {
  "prediction_id": "uuid",
  "filename": "image.jpg",
  "predictions": [...],
  "inference_time": 0.234,
  "timestamp": "2025-09-25T10:00:00Z"
}
```

#### Statistics Endpoint

```http
GET /statistics
Response: {
  "total_requests": 1247,
  "successful_predictions": 1198,
  "failed_predictions": 49,
  "average_inference_time": 0.287,
  "throughput": {
    "requests_per_minute": 45.3
  },
  "system_metrics": {...}
}
```

### Error Handling Strategy

Centralized error handling with structured responses:

```python
# HTTP 400: Client errors (invalid image format)
# HTTP 422: Validation errors (missing required fields)  
# HTTP 500: Server errors (model inference failure)
# HTTP 503: Service unavailable (model not loaded)
```

## Performance Optimizations

### Latency Optimization

1. **Model Preloading**: Load models at startup, not per request
2. **Async Processing**: Non-blocking image processing pipeline
3. **Connection Pooling**: Reuse database/cache connections
4. **Response Caching**: Cache results for identical requests

### Throughput Optimization

1. **Background Tasks**: Process non-critical tasks asynchronously
2. **Batch Processing**: Group similar requests when possible
3. **Resource Pooling**: Manage CPU/memory resources efficiently
4. **Horizontal Scaling**: Stateless design for easy scaling

### Memory Management

1. **Streaming Uploads**: Process large images without loading fully into memory
2. **Garbage Collection**: Explicit cleanup of large objects
3. **Connection Limits**: Prevent memory exhaustion under load

## Data Models

### Request Models

```python
class PredictionRequest(BaseModel):
    file: UploadFile
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

class StatisticsRequest(BaseModel):
    include_system_metrics: bool = True
    time_range: Optional[str] = None
```

### Response Models

```python
class Prediction(BaseModel):
    class_name: str
    confidence: float
    bounding_box: Optional[List[int]]

class PredictionResponse(BaseModel):
    prediction_id: str
    filename: str
    predictions: List[Prediction]
    inference_time: float
    timestamp: datetime
```

## Security Considerations

### Input Validation

- File type validation (JPEG, PNG, WebP only)
- File size limits (10MB maximum)
- Content validation to prevent malicious uploads
- Request rate limiting to prevent abuse

### Data Protection

- No persistent storage of uploaded images
- Secure temporary file handling
- Memory cleanup after processing
- No logging of sensitive data

### Container Security

- Non-root user execution
- Minimal base image (distroless/alpine)
- No unnecessary packages or services
- Read-only filesystem where possible

## Monitoring & Observability

### Metrics Collection

- **Request Metrics**: Count, duration, success/failure rates
- **Model Metrics**: Inference time, prediction confidence distribution
- **System Metrics**: CPU, memory, disk usage
- **Business Metrics**: Most common predictions, peak usage times

### Logging Strategy

- Structured JSON logging for machine readability
- Request correlation IDs for tracing
- Configurable log levels (DEBUG, INFO, WARN, ERROR)
- No sensitive data in logs (PII, uploaded content)

### Health Checks

- Deep health checks including model readiness
- Kubernetes-compatible liveness/readiness probes
- Graceful degradation strategies
- Automated alerting on failures

## Deployment Architecture

### Container Strategy

```dockerfile
# Multi-stage build for optimization
FROM python:3.11-slim as builder
# ... dependency installation

FROM python:3.11-slim as runtime
# ... minimal runtime environment
```

### Environment Configuration

- Environment-based configuration (12-factor app)
- Secrets management via environment variables
- Different configurations for dev/test/prod
- Feature flags for gradual rollouts

### Scalability Design

- Stateless application design for horizontal scaling
- Load balancing compatible
- Database-agnostic (can add persistence later)
- Microservice-friendly architecture

## Risk Mitigation

### Technical Risks

1. **Model Loading Failures**: Fallback models and graceful degradation
2. **Memory Leaks**: Comprehensive testing and monitoring
3. **Performance Degradation**: Load testing and optimization
4. **Security Vulnerabilities**: Regular security audits

### Operational Risks

1. **Deployment Issues**: Comprehensive testing in Docker environment
2. **Configuration Errors**: Validation and defaults for all settings
3. **Monitoring Gaps**: Comprehensive metrics and alerting

## Future Considerations

### Scalability Enhancements

- Database integration for persistent statistics
- Redis for distributed caching
- Message queues for async processing
- Kubernetes deployment configurations

### Feature Extensions

- Multiple model support
- Batch inference endpoints
- Webhook callbacks for long-running tasks
- A/B testing capabilities for model versions

### Performance Improvements

- GPU acceleration support
- Model quantization and optimization
- Edge deployment capabilities
- CDN integration for static assets

## Conclusion

This design balances simplicity with production readiness, meeting Robovision's immediate requirements while providing a solid foundation for future enhancements. The architecture emphasizes performance, observability, and maintainability - key qualities for a computer vision platform.

The modular design allows for easy extension and modification, while the comprehensive monitoring ensures operational excellence. The system is designed to integrate seamlessly with Robovision's existing infrastructure and development workflows.

---

**Design Approval**: Pending architect review  
**Implementation Timeline**: 7 hours  
