"""Minimal backend in front of the deployed FinBot runtime.

Website -> this server (/ask) -> AgentCore Runtime (invoke_agent_runtime) -> answer back.
No AWS keys in this file: boto3 finds them itself (your AWS_PROFILE on the laptop,
the service's IAM role in production).

Settings come from .env (see .env.example):
    AGENT_ARN        which deployed agent to call   (required)
    AGENT_ENDPOINT   which version label to use     (default: DEFAULT)
    AWS_REGION       where the agent lives          (default: ap-south-1)
    HOST / PORT      where this server listens      (default: 127.0.0.1 / 8000)

Run:
    uv run python backend/server.py
Then open http://localhost:8000/docs  ->  POST /ask  ->  "Try it out".
"""
import json
import os
import sys
import uuid

import boto3
import uvicorn
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

load_dotenv()

AGENT_ARN = os.getenv("AGENT_ARN")
if not AGENT_ARN:
    sys.exit("Set AGENT_ARN in .env (copy agent_arn from .bedrock_agentcore.yaml).")
AGENT_ENDPOINT = os.getenv("AGENT_ENDPOINT", "DEFAULT")
REGION = os.getenv("AWS_REGION", "ap-south-1")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

# Phone line to AgentCore. Credentials are picked up automatically by boto3.
client = boto3.client("bedrock-agentcore", region_name=REGION)
app = FastAPI(title="FinBot backend")


class Ask(BaseModel):
    prompt: str = "Give me a brief on NVDA"
    session_id: str | None = Field(None, examples=[None])  # send back the one you got in the response to continue the chat
    endpoint: str | None = Field(None, examples=[None])    # optional: override AGENT_ENDPOINT for this call


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.post("/ask")
def ask(q: Ask):
    # AgentCore needs a session id of at least 33 characters.
    # Empty or the Swagger placeholder "string" -> new chat. Short ids (e.g. "user1")
    # are padded the same way every time, so the same id still means the same chat.
    if not q.session_id or q.session_id == "string":
        session_id = f"{uuid.uuid4()}-finbot"
    elif len(q.session_id) < 33:
        session_id = f"finbot-session-{q.session_id}".ljust(33, "0")
    else:
        session_id = q.session_id

    endpoint = q.endpoint if q.endpoint and q.endpoint != "string" else AGENT_ENDPOINT
    try:
        resp = client.invoke_agent_runtime(
            agentRuntimeArn=AGENT_ARN,
            qualifier=endpoint,
            runtimeSessionId=session_id,
            payload=json.dumps({"prompt": q.prompt}).encode(),
        )
    except ClientError as e:
        # e.g. AccessDenied (wrong account / no permission) or ResourceNotFound (wrong ARN / endpoint)
        raise HTTPException(status_code=502, detail=e.response["Error"]["Message"])

    body = json.loads(resp["response"].read())  # what agentcore_runtime.py returns
    return {"answer": body.get("result"), "intent": body.get("intent"),
            "session_id": session_id, "endpoint": endpoint}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
