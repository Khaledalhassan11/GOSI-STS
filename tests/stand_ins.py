"""Stand-ins for the hosted hearing and thinking, for tests/callers.py: as slow as the real ones, and free.

    python tests/stand_ins.py [port]

Point a server at them with NABEH_STT_URL=http://127.0.0.1:9000/hear and
GROQ_BASE_URL=http://127.0.0.1:9000 (any keys), and VAD_THRESHOLD=0 so that the
callers' noise counts as speech.
"""

import asyncio
import json
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
WORKING = "السؤال: مدة صرف تعويض ساند.\n" + "النص: [1] تصرف المنفعة مدة اثني عشر شهراً متصلة أو متقطعة. " * 8 + "\nيتغير إذا: لا شيء.\nالحكم: اثنا عشر شهراً.\nالرد: "
REPLY = "مدة صرف التعويض 12 شهراً، متصلة أو متقطعة. وتكون ضمن 24 شهراً من تاريخ أول صرف."


@app.post("/hear")
async def hear(request: Request):
    await request.body()
    await asyncio.sleep(0.5)
    return {"text": "كم مدة صرف تعويض ساند؟"}


@app.get("/models")
async def models():
    return {"data": []}


@app.post("/chat/completions")
async def chat(request: Request):
    if not (await request.json()).get("stream"):
        await asyncio.sleep(0.4)
        return {"choices": [{"message": {"content": "كم مدة صرف تعويض التعطل عن العمل ساند؟"}}]}

    async def words():
        await asyncio.sleep(0.4)
        text = WORKING + REPLY
        for i in range(0, len(text), 4):  # a token at a time, some 300 a second
            yield "data: " + json.dumps({"choices": [{"delta": {"content": text[i : i + 4]}}]}) + "\n\n"
            await asyncio.sleep(0.003)
        yield "data: [DONE]\n\n"

    return StreamingResponse(words(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if sys.argv[1:] else 9000, log_level="warning")
