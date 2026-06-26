
import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_generate():
    """Test content generation with cache demonstration."""
    payload = {
        "business_name": "FitLife Coaching",
        "industry": "Health & Fitness",
        "target_audience": "Working professionals aged 25-40",
        "content_type": "instagram_caption",
        "tone": "motivational",
        "additional_context": "New year fitness challenge campaign"
    }

    print("🧪 Testing Mengo Smart Gateway\n")

    # Request 1: Fresh generation (API call)
    print("📤 Request 1: Fresh generation...")
    start = time.time()
    r1 = requests.post(f"{BASE_URL}/generate", json=payload)
    t1 = (time.time() - start) * 1000

    if r1.status_code == 200:
        data = r1.json()
        print(f"✅ Generated in {t1:.0f}ms")
        print(f"   Model: {data['model_used']}")
        print(f"   Cache Hit: {data['cache_hit']}")
        print(f"   Cost Saved: ${data['cost_saved']}")
        print(f"   State ID: {data['state_id']}")
    else:
        print(f"❌ Error: {r1.text}")
        return

    print()

    # Request 2: Same request -> CACHE HIT!
    print("📤 Request 2: Same request (should be CACHE HIT)...")
    start = time.time()
    r2 = requests.post(f"{BASE_URL}/generate", json=payload)
    t2 = (time.time() - start) * 1000

    if r2.status_code == 200:
        data = r2.json()
        print(f"⚡ Returned in {t2:.0f}ms (vs {t1:.0f}ms)")
        print(f"   Model: {data['model_used']}")
        print(f"   Cache Hit: {data['cache_hit']} 🔥")
        print(f"   Cost Saved: ${data['cost_saved']} 💰")

    print()

    # Check stats
    print("📊 Gateway Stats:")
    stats = requests.get(f"{BASE_URL}/stats").json()
    print(f"   Cached responses: {stats['cached_responses']}")
    print(f"   Estimated daily savings: ${stats['estimated_cost_saved_per_day']:.2f}")

if __name__ == "__main__":
    test_generate()
