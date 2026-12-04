from fastapi import FastAPI, HTTPException
import logging
import uuid
from datetime import datetime
from contextlib import asynccontextmanager
import numpy as np
import torch
import base64
import io
import os

import config as config
from api_models import userRequest, zipaResponse, timestampEntry
from zipa_transducer_inference import initialize_model

# Configure Logging
os.makedirs(config.LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{config.LOG_DIR}/app.log"),
        logging.StreamHandler()
    ],
)
logger = logging.getLogger(__name__)

# Set up persistent model
model = None
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load resources such as ML models once at startup and clean up at shutdown."""
    global model 
    logger.debug(f"config.MODEL_PATH: {config.MODEL_PATH}")
    logger.debug(f"config.BPE_MODEL_PATH: {config.BPE_MODEL_PATH}")
    model = initialize_model(config.MODEL_PATH,
                             config.BPE_MODEL_PATH,
                             )
    yield

    del model
    torch.cuda.empty_cache()

app = FastAPI(lifespan=lifespan)

# Make a simple check endpoint
@app.get("/healthcheck")
async def healthcheck():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

@app.post("/ipa-transcribe", response_model=zipaResponse)
async def ipa_transcribe(request: userRequest):

    api_response = dict()

    try:
        audio_bytes = base64.b64decode(request.audio)
        audio_array = np.frombuffer(audio_bytes, dtype=np.float32)
        audio = torch.tensor(audio_array)
    except Exception as e:
        logger.error(f"Error decoding audio file {request.filename}: {e}")
        raise HTTPException(status_code=400, detail="Invalid audio data")

    audio_length = len(audio)
    audio_shape = audio.shape
    logger.debug(
        f"Received audio file: {request.filename} | Length: {audio_length} samples | Shape: {audio_shape}"
    )
    try:
        decoding_results = model.inference([audio], return_timestamps=request.return_timestamps)
    except Exception as e:
        logger.error(f"Error during model inference for {request.filename}: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

    transcript = decoding_results.hyps[0][0]

    if request.return_timestamps:
        raw_timestamps = decoding_results.timestamps[0]
        logger.debug(f"Raw timestamps: {raw_timestamps}")
        timestamps = []
        for i, phone in enumerate(transcript):
            start = raw_timestamps[i]
            end = raw_timestamps[i + 1]
            timestamps.append(dict(phone=phone, start=start, end=end))
    else:
        timestamps = None

    api_response["response_id"] = str(uuid.uuid4())
    api_response["transcript"] = transcript
    api_response["timestamps"] = timestamps
    api_response["metadata"] = dict()
    api_response["metadata"]["timestamp"] = datetime.now().isoformat()
    api_response["metadata"]["api_version"] = config.API_VERSION

    logger.info(
        f"Response generated for audio file: {request.filename} - {api_response}"
    )

    return api_response