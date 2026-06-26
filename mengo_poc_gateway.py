
"""
Mengo Engine - Cost Optimizer & Reliability PoC
A FastAPI implementation demonstrating:
1. LLM Cost Optimization via Semantic Caching (Redis + Vector Similarity)
2. Reliable Multi-Step Generation with State Recovery
3. Auto-Fallback to alternate models on failure

Built for: Mengo Engine (AI Marketing Co-Founder)
Author: A 14-year-old Software Architect
"""

import os
import hashlib
import json
import asyncio
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import redis.asyncio as redis
import numpy as np
from sentence_transformers import SentenceTransformer

# --- Configuration ---
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight, fast embedding model
SIMILARITY_THRESHOLD = 0.92  # 92% similarity for cache hit
CACHE_TTL = 86400 * 7  # 7 days cache

# LiteLLM-style routing (mocked for PoC - replace with actual LiteLLM in production)
PRIMARY_MODEL = "gpt-4o"
FALLBACK_MODELS = ["gpt-4o-mini", "claude-3-haiku", "local-llama-3"]

# --- Redis Client ---
redis_client: Optional[redis.Redis] = None
embedding_model: Optional[SentenceTransformer] = None

# --- Pydantic Models ---

class MarketingRequest(BaseModel):
    business_name: str = Field(..., description="Business name for personalization")
    industry: str = Field(..., description="e.g., SaaS, E-commerce, Coaching")
    target_audience: str = Field(..., description="Who are you targeting?")
    content_type: str = Field(..., description="e.g., linkedin_post, email_sequence, campaign")
    tone: str = Field(default="professional", description="Content tone")
    additional_context: str = Field(default="", description="Any extra details")

class MarketingResponse(BaseModel):
    request_id: str
    content: str
    generated_at: str
    cache_hit: bool
    model_used: str
    cost_saved: float  # In USD
    generation_time_ms: float
    state_id: Optional[str] = None  # For recovery

class GenerationState(BaseModel):
    state_id: str
    business_name: str
    content_type: str
    status: str  # "pending", "completed", "failed", "resumed"
    steps_completed: List[str]
    partial_output: Optional[str] = None
    created_at: str
    updated_at: str

# --- Helper Functions ---

def generate_request_id(req: MarketingRequest) -> str:
    """Generate deterministic ID from request content."""
    content = f"{req.business_name}:{req.industry}:{req.target_audience}:{req.content_type}:{req.tone}:{req.additional_context}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

async def get_embedding(text: str) -> np.ndarray:
    """Generate embedding for text using sentence-transformers."""
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return embedding_model.encode(text, convert_to_numpy=True)

async def check_semantic_cache(embedding: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Check Redis for semantically similar cached responses.
    Uses vector similarity search on stored embeddings.
    """
    try:
        # Get all cached embeddings (in production, use Redis Vector DB or Qdrant)
        keys = await redis_client.keys("mengo:cache:*")
        if not keys:
            return None

        for key in keys:
            cached_data = await redis_client.get(key)
            if not cached_data:
                continue
            cached = json.loads(cached_data)
            cached_embedding = np.array(cached["embedding"])
            similarity = cosine_similarity(embedding, cached_embedding)

            if similarity >= SIMILARITY_THRESHOLD:
                return {
                    "content": cached["content"],
                    "similarity": similarity,
                    "model_used": cached.get("model_used", "cache"),
                    "original_request": cached.get("request", {})
                }
        return None
    except Exception as e:
        print(f"Cache check error: {e}")
        return None

async def store_in_cache(request_id: str, request: MarketingRequest, embedding: np.ndarray, content: str, model_used: str):
    """Store generated content in semantic cache."""
    cache_entry = {
        "request_id": request_id,
        "request": request.dict(),
        "embedding": embedding.tolist(),
        "content": content,
        "model_used": model_used,
        "cached_at": datetime.utcnow().isoformat()
    }
    await redis_client.setex(
        f"mengo:cache:{request_id}",
        CACHE_TTL,
        json.dumps(cache_entry)
    )

async def save_generation_state(state: GenerationState):
    """Save workflow state for crash recovery."""
    await redis_client.setex(
        f"mengo:state:{state.state_id}",
        86400 * 3,  # 3 days retention
        json.dumps(state.dict())
    )

async def get_generation_state(state_id: str) -> Optional[GenerationState]:
    """Retrieve saved state for recovery."""
    data = await redis_client.get(f"mengo:state:{state_id}")
    if data:
        return GenerationState(**json.loads(data))
    return None

# --- LLM Routing & Fallback (Mocked for PoC) ---

async def call_llm_with_fallback(prompt: str, preferred_model: str = PRIMARY_MODEL) -> tuple[str, str, float]:
    """
    Call LLM with automatic fallback on failure.
    Returns: (content, model_used, estimated_cost)
    """
    models_to_try = [preferred_model] + [m for m in FALLBACK_MODELS if m != preferred_model]

    for model in models_to_try:
        try:
            # --- MOCK: Replace with actual LiteLLM call in production ---
            # from litellm import acompletion
            # response = await acompletion(model=model, messages=[{"role": "user", "content": prompt}])
            # content = response.choices[0].message.content

            # Mock response for PoC demonstration
            await asyncio.sleep(0.1)  # Simulate API latency

            if model == "local-llama-3":
                content = f"[Generated via {model}]\n\n**Marketing Content for your business**\n\nThis is a high-quality marketing {prompt[:50]}..."
                cost = 0.001  # Local model = near zero cost
            else:
                content = f"[Generated via {model}]\n\n# Marketing Strategy\n\nBased on your business profile, here's a comprehensive marketing plan...\n\n{prompt[:100]}..."
                cost = 0.05 if "gpt-4o" in model else 0.01  # GPT-4o = expensive, mini = cheap

            return content, model, cost

        except Exception as e:
            print(f"Model {model} failed: {e}. Trying fallback...")
            continue

    raise HTTPException(status_code=503, detail="All LLM providers failed. Please try again later.")

# --- Core Generation Logic ---

async def generate_marketing_content(request: MarketingRequest) -> MarketingResponse:
    """
    Main generation pipeline with:
    1. Semantic cache check
    2. State-aware generation with recovery
    3. LLM routing with fallback
    4. Cost tracking
    """
    start_time = asyncio.get_event_loop().time()
    request_id = generate_request_id(request)

    # Step 1: Check if we have a saved state (recovery from crash)
    state_id = f"gen_{request_id}"
    saved_state = await get_generation_state(state_id)

    if saved_state and saved_state.status == "pending":
        # Resume from where we left off!
        print(f"🔄 Resuming generation {state_id} from step: {saved_state.steps_completed[-1]}")

    # Step 2: Build prompt embedding for semantic cache
    prompt_text = f"{request.business_name} {request.industry} {request.target_audience} {request.content_type} {request.tone} {request.additional_context}"
    embedding = await get_embedding(prompt_text)

    # Step 3: Check semantic cache
    cache_result = await check_semantic_cache(embedding)

    if cache_result:
        # CACHE HIT! Return cached content at $0 cost
        generation_time = (asyncio.get_event_loop().time() - start_time) * 1000
        return MarketingResponse(
            request_id=request_id,
            content=cache_result["content"],
            generated_at=datetime.utcnow().isoformat(),
            cache_hit=True,
            model_used=f"cache (similarity: {cache_result['similarity']:.2%})",
            cost_saved=0.05,  # Estimated cost of API call saved
            generation_time_ms=generation_time,
            state_id=state_id
        )

    # Step 4: CACHE MISS - Generate with LLM
    # Initialize state for recovery
    state = GenerationState(
        state_id=state_id,
        business_name=request.business_name,
        content_type=request.content_type,
        status="pending",
        steps_completed=["initialized", "cache_checked"],
        created_at=datetime.utcnow().isoformat(),
        updated_at=datetime.utcnow().isoformat()
    )
    await save_generation_state(state)

    # Build the actual prompt
    prompt = f"""
    You are Mengo Engine, an AI marketing co-founder.

    Business: {request.business_name}
    Industry: {request.industry}
    Target Audience: {request.target_audience}
    Content Type: {request.content_type}
    Tone: {request.tone}
    Additional Context: {request.additional_context}

    Generate a complete, ready-to-use marketing content piece.
    """

    try:
        # Step 5: Call LLM with fallback
        state.steps_completed.append("llm_calling")
        await save_generation_state(state)

        content, model_used, cost = await call_llm_with_fallback(prompt)

        # Step 6: Store in semantic cache for future $0 responses
        await store_in_cache(request_id, request, embedding, content, model_used)

        # Update state to completed
        state.status = "completed"
        state.steps_completed.append("completed")
        state.partial_output = content
        state.updated_at = datetime.utcnow().isoformat()
        await save_generation_state(state)

        generation_time = (asyncio.get_event_loop().time() - start_time) * 1000

        return MarketingResponse(
            request_id=request_id,
            content=content,
            generated_at=datetime.utcnow().isoformat(),
            cache_hit=False,
            model_used=model_used,
            cost_saved=0.0,  # This was a paid call
            generation_time_ms=generation_time,
            state_id=state_id
        )

    except Exception as e:
        # CRASH RECOVERY: Save failed state
        state.status = "failed"
        state.steps_completed.append(f"failed: {str(e)}")
        state.updated_at = datetime.utcnow().isoformat()
        await save_generation_state(state)
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

# --- FastAPI App ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage Redis connection lifecycle."""
    global redis_client
    redis_client = redis.from_url(REDIS_URL, decode_responses=True)
    print("✅ Connected to Redis")
    yield
    await redis_client.close()
    print("❌ Redis connection closed")

app = FastAPI(
    title="Mengo Engine - Smart LLM Gateway",
    description="Cost-optimized, reliable AI marketing generation with semantic caching",
    version="1.0.0",
    lifespan=lifespan
)

@app.post("/generate", response_model=MarketingResponse)
async def generate_content(request: MarketingRequest):
    """
    Generate marketing content with:
    - Semantic caching (return cached if >92% similar)
    - Auto-fallback on LLM failure
    - State tracking for crash recovery
    """
    return await generate_marketing_content(request)

@app.get("/state/{state_id}")
async def get_state(state_id: str):
    """Check generation state - useful for recovery after crashes."""
    state = await get_generation_state(state_id)
    if not state:
        raise HTTPException(status_code=404, detail="State not found")
    return state

@app.post("/resume/{state_id}")
async def resume_generation(state_id: str):
    """Resume a failed/pending generation from saved state."""
    state = await get_generation_state(state_id)
    if not state:
        raise HTTPException(status_code=404, detail="State not found")

    if state.status == "completed":
        return {"message": "Generation already completed", "state": state}

    # Reconstruct request from state and regenerate
    # In production, you'd resume from partial_output, not restart
    request = MarketingRequest(
        business_name=state.business_name,
        industry="unknown",  # Would be stored in full state
        target_audience="unknown",
        content_type=state.content_type,
        tone="professional",
        additional_context=""
    )

    return await generate_marketing_content(request)

@app.get("/stats")
async def get_stats():
    """Get cache hit rate and cost savings stats."""
    keys = await redis_client.keys("mengo:cache:*")
    state_keys = await redis_client.keys("mengo:state:*")
    return {
        "cached_responses": len(keys),
        "active_states": len(state_keys),
        "estimated_cost_saved_per_day": len(keys) * 0.05,  # $0.05 per cached response
        "cache_hit_threshold": f"{SIMILARITY_THRESHOLD:.0%}"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        await redis_client.ping()
        return {"status": "healthy", "redis": "connected", "service": "mengo-gateway"}
    except:
        return {"status": "unhealthy", "redis": "disconnected", "service": "mengo-gateway"}


# --- Run Instructions ---
"""
1. Install dependencies:
   pip install fastapi uvicorn redis sentence-transformers numpy pydantic

2. Start Redis (Docker):
   docker run -d -p 6379:6379 redis:alpine

3. Run the app:
   uvicorn main:app --reload --port 8000

4. Test with curl:
   curl -X POST "http://localhost:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "business_name": "TechStart SaaS",
       "industry": "SaaS",
       "target_audience": "Small business owners",
       "content_type": "linkedin_post",
       "tone": "professional",
       "additional_context": "Launching new AI feature"
     }'

5. Same request dobara bhejo -> Cache hit hoga, $0 cost!
"""
