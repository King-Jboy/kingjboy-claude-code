import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const proxyBase = process.env.FCC_PROXY_BASE || "http://3.88.202.113:8082";
const proxyToken = process.env.FCC_PROXY_TOKEN || "";
const port = Number(process.env.PORT || 4173);
const dist = fileURLToPath(new URL("./dist", import.meta.url));

const types = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json",
  ".woff2": "font/woff2",
};

function send(res, status, body, headers = {}) {
  res.writeHead(status, headers);
  res.end(body);
}

async function serveStatic(urlPath, res) {
  const requested = urlPath === "/" ? "/index.html" : urlPath;
  const filePath = normalize(join(dist, requested));
  if (!filePath.startsWith(dist)) {
    send(res, 403, "Forbidden");
    return;
  }
  try {
    const body = await readFile(filePath);
    send(res, 200, body, {
      "content-type": types[extname(filePath)] || "application/octet-stream",
    });
  } catch {
    const index = await readFile(join(dist, "index.html"));
    send(res, 200, index, { "content-type": types[".html"] });
  }
}

async function forward(req, res) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const headers = { accept: req.headers.accept || "*/*" };
  const contentType = req.headers["content-type"];
  if (contentType) headers["content-type"] = contentType;
  if (proxyToken) headers.authorization = `Bearer ${proxyToken}`;
  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  const upstream = await fetch(`${proxyBase}${req.url}`, {
    method: req.method,
    headers,
    body: hasBody ? Buffer.concat(chunks) : undefined,
  });
  res.writeHead(upstream.status, {
    "content-type": upstream.headers.get("content-type") || "application/json",
    "cache-control": "no-cache",
  });
  if (!upstream.body) {
    res.end();
    return;
  }
  const reader = upstream.body.getReader();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    res.write(value);
  }
  res.end();
}

createServer((req, res) => {
  const url = new URL(req.url || "/", "http://localhost");
  const run = url.pathname.startsWith("/v1")
    ? forward(req, res)
    : serveStatic(url.pathname, res);
  run.catch((error) => {
    send(res, 502, JSON.stringify({ error: { message: error.message } }), {
      "content-type": "application/json",
    });
  });
}).listen(port, () => {
  console.log(`Chat is on http://127.0.0.1:${port}`);
});
