# Deploying CausalWay Studio with Docker

One image: the React front end, the FastAPI service and the Python library, served by one
uvicorn process on port 8123. The files involved are `Dockerfile`, `.dockerignore` and
`docker-compose.yml` in the repository root, plus `docker/constraints.txt`.

## Run the released image

Every version tag publishes `ghcr.io/sdm-tib/causalway:<version>` (and `:latest`) for linux/amd64
and linux/arm64 (`.github/workflows/docker.yml`). With `docker-compose.yml` on the server:

```bash
docker compose pull               # ghcr.io/sdm-tib/causalway:latest; CAUSALWAY_TAG=1.0.0 pins a version
docker compose up -d
```

Or with no files at all:

```bash
docker run -d --name causalway --restart unless-stopped -p 127.0.0.1:8123:8123 \
    --memory 8g --tmpfs /tmp:size=2g ghcr.io/sdm-tib/causalway:1.0.0
```

## Build and run from source

On the server, from the repository root:

```bash
docker compose up -d --build      # build and start
docker compose logs -f            # follow the log
docker compose ps                 # "healthy" once /api/samples answers
docker compose down               # stop: deletes every project held in memory
```

Build on the server itself, so the image matches its CPU architecture. Both linux/amd64 and
linux/arm64 resolve to wheels only (no compiler needed). The image uses CPU-only torch, so
there is no CUDA and no GPU requirement.

`docker/constraints.txt` pins every direct dependency to the versions the paper's numbers
were produced with. `requirements.txt` stays as lower bounds for people installing by hand.

## Settings (environment or `.env` next to `docker-compose.yml`)

| variable | default | meaning |
|---|---|---|
| `CAUSALWAY_PORT` | `8123` | host port, bound to `127.0.0.1` only |
| `CAUSALWAY_MEMORY` | `8g` | container memory cap |
| `CAUSALWAY_THREADS` | `4` | `OMP_NUM_THREADS` / `MKL_NUM_THREADS` |
| `DEEPSEEK_KEY`, `OPENAI_API_KEY`, `KIMI_KEY`, `GLM_KEY`, `ANTHROPIC_API_KEY`, `LLM_API_KEY` | not passed | GES-Prior's LLM keys. **Commented out in `docker-compose.yml`**: the TIB public instance runs without any key. Uncomment one only on a private instance. |

No key is ever baked into the image (`.dockerignore` is an allow-list, and it also excludes
`.env` and `*.key` inside the allowed directories).

## Behind a reverse proxy (TLS)

The port is bound to the loopback interface on purpose. Put nginx, Apache or Traefik in front of
it with TLS. Two constraints apply:

1. **Serve it at the root of a (sub)domain**, e.g. `https://causalway.example.org/`, not under
   a path like `https://example.org/causalway/`. The front end calls absolute `/api/...` paths.
2. **Allow long requests.** Discovery with DAG-GNN or GES-Prior can run for minutes on one
   request. Set the proxy read timeout to at least 600 s, and keep its keep-alive timeout
   below uvicorn's 75 s.

Minimal nginx:

```nginx
server {
    listen 443 ssl;
    server_name causalway.example.org;
    # ssl_certificate ...; ssl_certificate_key ...;
    client_max_body_size 200m;          # KG uploads
    location / {
        proxy_pass http://127.0.0.1:8123;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
```

## What a public instance exposes (read before opening it to the internet)

Studio was built as a single-user workbench. There is no login. On a public URL:

- **Every visitor can see every project.** `GET /api/projects` lists all projects, and any
  project ID gives full access. Each page load creates a new project.
- **Projects live in memory and are never evicted.** A restart (or hitting `CAUSALWAY_MEMORY`)
  deletes all of them. Studio's Export menu is the only way to keep one. `restart:
  unless-stopped` brings the service back after an out-of-memory kill.
- **CORS allows every origin** (`allow_origins=["*"]`).
- **No LLM keys (the shipped configuration).** With a key, any visitor could start GES-Prior
  runs on that account (about 400k tokens per run on the benchmark networks). Without one,
  GES-Prior runs from imported priors (Studio's priors import, e.g. `results/priors_*.json`),
  and every other method, all fitting and all inference work.
- **One worker.** Projects are held in that process's memory, so `--workers` must stay 1. Long
  discovery runs execute in background threads, and the proxy timeout must cover them.

Options, from cheapest to most work: (a) restrict the vhost to the institute network or put
basic auth in the proxy; (b) a nightly `docker compose restart` to drop old projects; (c) code
changes (hide the project list, per-session ownership, eviction, upload caps). Option (c) is not
implemented.

## Updating

```bash
docker compose pull && docker compose up -d      # released image
git pull && docker compose up -d --build         # from source
```

Projects in memory are lost on every update, so tell users to export first.

## Checking the image without the web UI

```bash
docker compose exec causalway python examples/quickstart.py   # whole path, ~1 min
docker compose exec causalway python -c "import castle, dowhy, pgmpy, torch; print('ok')"
```
