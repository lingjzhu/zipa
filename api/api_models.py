from pydantic import BaseModel

class userRequest(BaseModel):
    filename: str 
    audio: str  # Base64-encoded audio data
    return_timestamps: bool = False

class timestampEntry(BaseModel):
    phone: str
    start: float
    end: float

class zipaResponse(BaseModel):
    response_id: str
    transcript: str
    timestamps: list[timestampEntry] | None = None
    metadata: dict