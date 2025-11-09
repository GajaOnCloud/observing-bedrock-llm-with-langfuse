"""
Simple Traced Chatbot with Langfuse v3 (Decorator-Based) + AWS Bedrock
=======================================================================

This chatbot demonstrates the latest Langfuse SDK (v3.9+) with the @observe
decorator pattern. It's cleaner, more Pythonic, and requires less boilerplate.

What changed from v2:
1. @observe decorator automatically handles trace creation
2. Less manual span management
3. Context managers for finer control
4. Built on OpenTelemetry for better integration

This example uses AWS Bedrock for the LLM instead of OpenAI, showing how
provider-agnostic Langfuse tracing really is.

Let's build it!
"""
"""
Simple Traced Chatbot with Langfuse v3.9.1 (Decorator-Based) + AWS Bedrock
===========================================================================

This chatbot demonstrates Langfuse SDK v3.9.1 with the @observe decorator.
Fixed for actual v3.9.1 API (langfuse_context doesn't exist).

This example uses AWS Bedrock for the LLM.
"""

from fastapi import FastAPI
from pydantic import BaseModel
import boto3
import os
from datetime import datetime
import json

# Langfuse v3.9.1 - decorators are top-level
from langfuse import observe, Langfuse
from dotenv import load_dotenv

# ============================================================================
# STEP 0: Load Environment Variables
# ============================================================================

load_dotenv()
print("✔ Environment variables loaded from .env file")

# ============================================================================
# STEP 1: Initialize Our Tools
# ============================================================================

app = FastAPI(title="Traced Chatbot with Bedrock (Langfuse v3.9.1)")

# Initialize AWS Bedrock client
bedrock_region = os.getenv("AWS_REGION", "us-west-2")
bedrock_client = boto3.client(
    "bedrock-runtime",
    region_name=bedrock_region,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
)
print(f"✔ Connected to AWS Bedrock in {bedrock_region}")

# Initialize Langfuse (v3.9.1)
langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000")
)
print("✔ Connected to Langfuse v3.9.1")

# ============================================================================
# STEP 2: Define Request/Response Models
# ============================================================================

class ChatRequest(BaseModel):
    """What the user sends us"""
    message: str
    user_id: str = "anonymous"

class ChatResponse(BaseModel):
    """What we send back to the user"""
    response: str
    trace_id: str
    trace_url: str
    tokens_used: int
    model: str

# ============================================================================
# STEP 3: The Main Chat Endpoint
# ============================================================================

@app.post("/chat")
@observe(name="chat_endpoint")
def chat(request: ChatRequest):
    """
    Main chat endpoint with @observe decorator.
    
    The decorator automatically:
    1. Creates a trace
    2. Captures inputs/outputs
    3. Measures execution time
    """
    
    print(f"📝 Chat request from {request.user_id}: {request.message[:50]}...")
    
    # Call the Bedrock function
    llm_response = call_bedrock(message=request.message, user_id=request.user_id)
    
    # Process the response
    final_response = process_response(llm_response=llm_response)
    
    print(f"✅ Chat completed")
    
    # Generate trace URL (you can get the actual trace ID from Langfuse dashboard)
    trace_url = f"{os.getenv('LANGFUSE_HOST', 'http://localhost:3000')}/traces"
    
    return ChatResponse(
        response=final_response["text"],
        trace_id="generated-automatically",  # Langfuse generates this
        trace_url=trace_url,
        tokens_used=final_response["tokens"],
        model=final_response["model"]
    )

# ============================================================================
# STEP 4: Call AWS Bedrock (Also Decorated!)
# ============================================================================

@observe(name="bedrock_llm_call")
def call_bedrock(message: str, user_id: str):
    """
    Call AWS Bedrock Claude model.
    Automatically nested under chat_endpoint.
    """
    
    bedrock_model_id = os.getenv(
        "BEDROCK_MODEL_ID",
        "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    
    print(f"  🤖 Calling Bedrock with model: {bedrock_model_id}")
    print(f"  📨 Message: {message[:50]}...")
    
    request_body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 500,
        "messages": [
            {
                "role": "user",
                "content": message
            }
        ],
        "system": "You are a helpful assistant that explains things simply.",
        "temperature": 0.7
    }
    
    # Call Bedrock
    response = bedrock_client.invoke_model(
        modelId=bedrock_model_id,
        body=json.dumps(request_body)
    )
    
    # Parse response
    response_body = json.loads(response["body"].read())
    
    result = {
        "text": response_body["content"][0]["text"],
        "input_tokens": response_body["usage"]["input_tokens"],
        "output_tokens": response_body["usage"]["output_tokens"],
        "tokens": response_body["usage"]["input_tokens"] + response_body["usage"]["output_tokens"],
        "model": bedrock_model_id
    }
    
    print(f"  ✔ Got response ({result['tokens']} tokens)")
    
    return result

# ============================================================================
# STEP 5: Process Response (Also Decorated!)
# ============================================================================

@observe(name="response_processing")
def process_response(llm_response: dict):
    """
    Process the LLM response.
    Automatically nested under chat_endpoint.
    """
    
    print(f"  🔄 Processing response...")
    
    processed = {
        "text": llm_response["text"],
        "tokens": llm_response["tokens"],
        "model": llm_response["model"]
    }
    
    print(f"  ✔ Processing complete")
    
    return processed

# ============================================================================
# STEP 6: Health Check Endpoints
# ============================================================================

@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "Bedrock Chatbot (Langfuse v3.9.1) is running!",
        "provider": "aws_bedrock"
    }

@app.get("/")
def root():
    """Root endpoint with usage instructions"""
    bedrock_model_id = os.getenv(
        "BEDROCK_MODEL_ID",
        "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    
    return {
        "message": "Welcome to the Traced Chatbot with AWS Bedrock (Langfuse v3.9.1)",
        "model": bedrock_model_id,
        "sdk_version": "langfuse v3.9.1",
        "usage": {
            "endpoint": "POST /chat",
            "example": {
                "message": "What is observability?",
                "user_id": "demo_user"
            }
        },
        "view_traces": f"{os.getenv('LANGFUSE_HOST', 'http://localhost:3000')}/traces"
    }

# ============================================================================
# STEP 7: Startup & Shutdown
# ============================================================================

@app.on_event("shutdown")
def shutdown_event():
    """Flush remaining traces on shutdown."""
    print("\n🔄 Flushing remaining traces...")
    langfuse_client.flush()
    print("✅ All traces sent to Langfuse")

# ============================================================================
# STEP 8: Start the Server
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print("🚀 STARTING TRACED CHATBOT WITH AWS BEDROCK (LANGFUSE v3.9.1)")
    print("="*70)
    
    # Verify credentials
    required_keys = {
        "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
        "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
        "LANGFUSE_PUBLIC_KEY": os.getenv("LANGFUSE_PUBLIC_KEY"),
        "LANGFUSE_SECRET_KEY": os.getenv("LANGFUSE_SECRET_KEY")
    }
    
    missing = [key for key, value in required_keys.items() if not value]
    
    if missing:
        print(f"\n❌ Missing required environment variables:")
        for key in missing:
            print(f"   - {key}")
        print("\nSet them with:")
        print("  export AWS_ACCESS_KEY_ID='your-access-key'")
        print("  export AWS_SECRET_ACCESS_KEY='your-secret-key'")
        print("  export AWS_REGION='us-west-2'")
        print("  export LANGFUSE_PUBLIC_KEY='pk-lf-your-key'")
        print("  export LANGFUSE_SECRET_KEY='sk-lf-your-key'")
        exit(1)
    
    print("\n✅ All credentials verified!")
    
    bedrock_model_id = os.getenv(
        "BEDROCK_MODEL_ID",
        "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    print(f"📊 Using Bedrock model: {bedrock_model_id}")
    print(f"🔗 View traces: {os.getenv('LANGFUSE_HOST', 'http://localhost:3000')}/traces")
    print(f"📚 Langfuse SDK: v3.9.1")
    
    print(f"\n🌐 Starting server on http://localhost:8000")
    print("\n🧪 Test with:")
    print('   curl -X POST http://localhost:8000/chat \\')
    print('     -H "Content-Type: application/json" \\')
    print('     -d \'{"message":"Explain quantum computing","user_id":"test"}\'')
    
    print("\n" + "="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)

# ============================================================================
# KEY DIFFERENCES: Langfuse v2 (Manual) vs v3 (Decorators)
# ============================================================================
"""
📊 LANGFUSE v2 (OLD - Manual Tracing)
---------------------------------------
trace = langfuse.trace(id=trace_id, name="chat")
span = trace.span(name="llm_call")
gen = trace.generation(name="bedrock", input=msg, output=result)
span.end()
trace.update(output=final)
langfuse.flush()

❌ Boilerplate-heavy
❌ Easy to forget span.end()
❌ Manual context management
❌ Requires UUID generation


🎯 LANGFUSE v3 (NEW - Decorator-Based)
--------------------------------------
@observe(name="chat")
def chat(request):
    @observe(name="llm_call")
    def call_llm():
        return result
    return call_llm()

✅ Minimal boilerplate
✅ Automatic nesting
✅ Pythonic decorators
✅ Context automatically managed
✅ Works with async/await
✅ Built on OpenTelemetry


🔄 HOW v3 DECORATORS WORK
--------------------------
1. @observe decorator intercepts function
2. Automatically creates span with function name
3. Captures input, output, execution time
4. Nests under parent trace using context vars
5. On completion, records all metrics

Example trace structure:
╭─ chat (main trace, created by @observe)
│  ├─ bedrock_llm_call (child span, also @observe)
│  │  └─ (Bedrock API call)
│  └─ response_processing (child span)
│     └─ (Response processing)
╰─ Result: Complete tree with all timings


✨ CONTEXT MANAGEMENT (NEW)
---------------------------
Use langfuse_context to access current span:

# Get the current trace
trace = langfuse_context.get_current_trace()

# Get the current observation (span/generation)
obs = langfuse_context.get_current_observation()

# Update metadata on the fly
obs.metadata = {...}
obs.user_id = "user123"

# Flush when done
langfuse_context.flush()


🚀 MIGRATION PATH: v2 → v3
---------------------------
BEFORE (v2):
    from langfuse import Langfuse
    langfuse = Langfuse()
    
    trace = langfuse.trace(name="chat")
    span = trace.span(name="process")
    span.end()

AFTER (v3):
    from langfuse.decorators import observe, langfuse_context
    
    @observe(name="chat")
    def chat():
        process()
    
    @observe(name="process")
    def process():
        pass


📦 INSTALL v3
--------------
pip install langfuse>=3.9.0

Requires Python 3.9+
"""

# ============================================================================
# ENVIRONMENT FILE (.env) EXAMPLE
# ============================================================================
"""
# AWS Credentials
AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE
AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
AWS_REGION=us-east-1

# Bedrock Model
BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0

# Langfuse v3 Credentials
LANGFUSE_PUBLIC_KEY=pk-lf-xxxxxxxxxxxxxxxxxxx
LANGFUSE_SECRET_KEY=sk-lf-xxxxxxxxxxxxxxxxxxx
LANGFUSE_HOST=http://localhost:3000

# For production:
# LANGFUSE_HOST=https://cloud.langfuse.com
"""

# ============================================================================
# SETUP INSTRUCTIONS
# ============================================================================
"""
1. INSTALL DEPENDENCIES
   pip install fastapi uvicorn boto3 python-dotenv langfuse>=3.9.0

2. GET AWS CREDENTIALS
   - Go to AWS IAM Console
   - Create user with Bedrock access
   - Enable Claude models in Bedrock console

3. GET LANGFUSE CREDENTIALS
   - Sign up at cloud.langfuse.com (or self-host)
   - Get Public and Secret keys

4. CREATE .env FILE
   (See example above)

5. START LANGFUSE (if self-hosting)
   docker run -p 3000:3000 langfuse/langfuse:latest

6. RUN THE CHATBOT
   python chatbot_bedrock_langfuse_v3.py

7. TEST IT
   curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message":"Explain observability","user_id":"test"}'

8. VIEW TRACES
   - Open http://localhost:3000/traces (or cloud.langfuse.com)
   - See your trace with automatic nesting!
"""