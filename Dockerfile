# Single-container deploy: Render, and any host that hands you one $PORT.
#
# Two stages. The first builds the browser UI (React + Tailwind, source in
# web/) into demo/app/; the second runs the Python agent and serves that
# build. Node never reaches the runtime image.
#
# Turn detection runs on onnxruntime and everything else is a hosted API, so a
# slim CPU image is enough.

FROM node:22-slim AS ui
WORKDIR /ui
# The lockfile first, so a source-only change does not reinstall the world.
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
# The UI imports the realtime client and the dashboard's deriving rules from
# demo/, and the build copies the audio worklets out of it, so those have to
# be present at the path the source expects: one level above the app.
COPY demo/ws/ /demo/ws/
COPY demo/worklets/ /demo/worklets/
COPY demo/dashboard-derive.js /demo/dashboard-derive.js
RUN npm run build


FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
# Hand freed memory back to the system: the plan has 512 MB.
ENV MALLOC_ARENA_MAX=2
ENV MALLOC_TRIM_THRESHOLD_=131072
ENV MALLOC_MMAP_THRESHOLD_=131072

WORKDIR /usr/src/app

# libgomp1: onnxruntime's OpenMP runtime, which its Linux wheels link against.
# libsndfile1: dlopened by audio wheels; small, and cheaper than a rebuild to find out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Requirements first so dependency layers survive source-only changes.
COPY requirements-gosi.txt demo/requirements.txt ./deps/
RUN pip install --no-cache-dir -r deps/requirements-gosi.txt -r deps/requirements.txt

COPY . .
COPY --from=ui /demo/app/ ./demo/app/

EXPOSE 7860
# Invoked through bash rather than as an executable: the repo is developed on
# Windows, where git does not record the execute bit, so ./render-start.sh
# would arrive here unrunnable.
CMD ["bash", "./render-start.sh"]
