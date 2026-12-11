# Hosted engine image (spec 8.6). Not built on the build host (no Docker).
# The spec also asks for CPU torch and the model weights in this image; that is NOT done here
# (DEVIATIONS 93): add `pip install torch --index-url https://download.pytorch.org/whl/cpu` and
# the weights once the AI models pack exists.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir . && useradd -m yourtradinghelp && mkdir /data && chown yourtradinghelp /data
COPY --from=web /web/dist /srv/web
USER yourtradinghelp
ENV YOURTRADINGHELP_DEFAULT_CONFIG=/app/config
VOLUME /data
EXPOSE 8000
CMD ["yourtradinghelp-engine", "--mode", "hosted", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/data"]
