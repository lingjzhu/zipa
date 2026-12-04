#!/bin/bash

# cd /root/zipa

export PYTHONPATH=/icefall:

# Any other environmental variables
export $(xargs < .env)

pip install "fastapi[standard]"

# Start server for basic development
uvicorn --app-dir=api/ main:app