# TLS and Production Security Deployment

BloodyDB's built-in HTTP/1.1 + SSE + WebSocket + gRPC server intentionally has zero external TLS
crate dependencies (`--locked` offline builds) and binds to loopback (`127.0.0.1`) by default.

For any non-loopback or multi-tenant deployment, terminate TLS 1.3 at a reverse proxy on the same
host and bind BloodyDB strictly to loopback with role-scoped bearer keys.

## 1. Configure Role-Scoped Credentials

Set an admin token for maintenance operations (`POST /v1/flush`, `POST /v1/compact`, cross-tenant
branch drops) and per-tenant agent keys for application clients:

```bash
export BLOODYDB_ADMIN_TOKEN="$(openssl rand -hex 32)"
# Format: secret=tenant_id[:agent_id][:agent|admin]
export BLOODYDB_KEYS="$(openssl rand -hex 24)=1:7:agent,$(openssl rand -hex 24)=2:1:agent"

bloodydb serve --addr 127.0.0.1:7420 --data-dir /var/lib/bloodydb --dim 1536
```

- Agent keys are pinned to their bound `(tenant_id, agent_id)`. Passing a conflicting
  `X-Tenant-Id`, `X-Agent-Id`, or `X-Admin-Override: true` header is rejected with `403 Forbidden`.
- Only `Admin` tokens can enable `X-Admin-Override`, flush or compact `main`, or drop another
  tenant's branch.
- Tokens are passed via environment variables (never CLI flags) and are never written to logs.

## 2. Reverse-Proxy TLS Termination (Caddy)

Caddy provides automatic TLS 1.3 certificates and native SSE / WebSocket pass-through:

```caddyfile
db.internal.example.com {
    reverse_proxy 127.0.0.1:7420 {
        flush_interval -1
    }
}
```

## 3. Reverse-Proxy TLS Termination (nginx with mTLS)

```nginx
upstream bloodydb_loopback {
    server 127.0.0.1:7420;
}

server {
    listen 443 ssl http2;
    server_name db.internal.example.com;

    ssl_certificate     /etc/ssl/certs/bloodydb.crt;
    ssl_certificate_key /etc/ssl/private/bloodydb.key;
    ssl_protocols       TLSv1.3;

    # Optional mutual TLS for service-to-service callers
    ssl_client_certificate /etc/ssl/certs/internal-ca.crt;
    ssl_verify_client      on;

    location / {
        proxy_pass http://bloodydb_loopback;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_buffering off;
        proxy_read_timeout 3600s;
    }
}
```
