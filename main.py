import os
import json
import base64

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import vision
from google.protobuf.json_format import MessageToDict
from google.oauth2 import service_account
from fastapi.responses import JSONResponse
from openai import OpenAI

load_dotenv()

from rate_limit import enforce_rate_limit  # noqa: E402  (reads its settings from .env)

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024  # room for the rest of the form
MAX_LABEL_CHARS = 8000

# ---------- Initialize OpenAI client ----------
openai_client = None
try:
    openai_client = OpenAI()
    print("INFO: OpenAI client initialized successfully.")
except Exception as e:
    print(f"ERROR: Failed to initialize OpenAI Client: {e}")

# ---------- Initialize Google Vision client ----------
vision_client = None

def initialize_vision_client():
    global vision_client
    
    json_base64 = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
    if json_base64:
        try:
            key_json_bytes = base64.b64decode(json_base64)
            key_json_str = key_json_bytes.decode("utf-8")
            key_info = json.loads(key_json_str)
            credentials = service_account.Credentials.from_service_account_info(key_info)
            vision_client = vision.ImageAnnotatorClient(credentials=credentials)
            print("INFO: Vision client initialized from GOOGLE_APPLICATION_CREDENTIALS_JSON.")
            return
        except Exception as e:
            print(f"ERROR: Could not initialize from GOOGLE_APPLICATION_CREDENTIALS_JSON: {e}")

    try:
        vision_client = vision.ImageAnnotatorClient()
        print("INFO: Vision client initialized using ADC or path.")
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to initialize Vision client: {e}")
        raise RuntimeError("Failed to initialize Google Vision client.")

initialize_vision_client()

# ---------- FastAPI setup ----------
app = FastAPI()

origins = [
    "http://localhost:5173",
    "https://ingredienthealthcheck.netlify.app",
    "https://healthcheck-backend-g2hd.onrender.com"
]



@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Refuse oversized uploads before any of the file is read."""
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "The upload size is missing."}, status_code=411)
        if int(length) > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "The image is too large. The limit is 10 MB."}, status_code=413)
    return await call_next(request)


# Added last so that error responses above also carry the CORS headers
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def is_supported_image(data: bytes) -> bool:
    """Check the file's own signature, because its name and type can be faked."""
    return (
        data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM"))
        or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


# ---------- Google Vision image processing ----------
def vision_process_uploaded_image(image_file: UploadFile):
    if vision_client is None:
        raise HTTPException(status_code=500, detail="Vision client not initialized.")
        
    try:
        image_content = image_file.file.read(MAX_IMAGE_BYTES + 1)
    except Exception as e:
        print(f"Upload read error: {e}")
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    if len(image_content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="The image is too large. The limit is 10 MB.")
    if not is_supported_image(image_content):
        raise HTTPException(status_code=415, detail="Please upload a JPEG, PNG, WebP, GIF or BMP image.")

    try:
        image = vision.Image(content=image_content)

        features = [
            vision.Feature(type_=vision.Feature.Type.TEXT_DETECTION),
            vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION),
        ]

        response = vision_client.annotate_image({"image": image, "features": features})
        vision_results = MessageToDict(response._pb)

        detected_text = (vision_results.get("textAnnotations") or [{}])[0].get("description", "").strip() or "No text detected."
        labels = [
            f"{label.get('description')} (Score: {round(float(label.get('score', 0)), 2)})"
            for label in vision_results.get("labelAnnotations", [])[:5]
        ]

        return {"text": detected_text, "labels": labels}

    except Exception as e:
        print(f"Cloud Vision API Error: {e}")
        raise HTTPException(status_code=502, detail="Could not read the label. Please try again later.")


# ---------- OpenAI analysis ----------
def analyze_with_openai(detected_text: str, labels: list) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        return "LLM Analysis failed: OPENAI_API_KEY not configured on the server."

    prompt = f"""
    You are an expert food and health analyst. Your task is to analyze a food label.

    --- RAW TEXT (OCR) ---
    {detected_text[:MAX_LABEL_CHARS]}

    --- DETECTED OBJECTS ---
    {', '.join(labels)}

    --- ANALYSIS INSTRUCTIONS ---
    1. Identify the main ingredients.
    2. Provide a short health summary (focus on allergens, sugar/salt, or harmful additives).
    3. Clearly mention whether the product is SAFE or NON-SAFE for consumption.
    4. Keep the entire analysis under 200 words.
    """

    try:
        # Modern OpenAI SDK call
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=600,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert food and health analyst providing concise, actionable summaries."
                },
                {"role": "user", "content": prompt.strip()},
            ]
        )

        # Try extracting content from multiple possible formats
        summary_content = None

        # Old format
        if hasattr(response.choices[0], "message") and getattr(response.choices[0].message, "content", None):
            summary_content = response.choices[0].message.content
        # New SDK format fallback
        elif hasattr(response, "output"):
            try:
                summary_content = response.output[0].content[0].text
            except Exception:
                summary_content = None
        # Legacy text format fallback
        elif hasattr(response.choices[0], "text"):
            summary_content = response.choices[0].text

        if not summary_content or not summary_content.strip():
            print("⚠️ WARN: OpenAI returned empty content. Full response:")
            print(response)
            return "LLM could not generate an analysis. Please upload a clearer or more detailed food label."

        # Log to console for backend debugging
        print(f"✅ LLM Output (first 80 chars): {summary_content[:80]}...")

        return summary_content.strip()

    except Exception as e:
        print(f"OpenAI API Error: {e}")
        raise HTTPException(status_code=502, detail="The analysis failed. Please try again later.")


# ---------- Main Endpoint ----------
# A plain "def" so FastAPI runs the slow network calls in a worker thread
@app.post("/", dependencies=[Depends(enforce_rate_limit)])
def analyze_image_endpoint(image_file: UploadFile = File(...)):
    vision_results = vision_process_uploaded_image(image_file)
    detected_text = vision_results["text"]
    labels = vision_results["labels"]

    print(f"INFO: Vision detected {len(detected_text)} characters and {len(labels)} labels.")
    
    openai_summary = analyze_with_openai(detected_text, labels)

    return {
        "summary": openai_summary,
        "raw_text_detected": detected_text,
        "detected_labels": labels
    }
