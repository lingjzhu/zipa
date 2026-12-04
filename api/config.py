import os
import logging

API_VERSION = "0.1.0"
LOG_DIR = "logs"
LOG_LEVEL = logging.INFO
DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_DIR = os.getenv("MODEL_DIR", "zipformer_weights")
MODEL_PATH = os.path.join(MODEL_DIR, "zipa_large_noncausal_500000_avg10.pth")
BPE_MODEL_PATH = "ipa_simplified/unigram_127.model"
SAMPLE_RATE = 16000