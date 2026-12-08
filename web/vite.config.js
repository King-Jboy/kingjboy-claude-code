import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.FCC_PROXY_BASE || "http://3.88.202.113:8082";
  const token = env.FCC_PROXY_TOKEN || "";
  return {
    plugins: [react(), proxyPlugin(target, token)],
    server: { port: 5188, strictPort: true },
  };
});

function proxyPlugin(target, token) {
  return {
    name: "fcc-proxy",
    configureServer(server) {
      server.middlewares.use("/v1", async (req, res) => {
        const chunks = [];
        for await (const chunk of req) chunks.push(chunk);
        try {
          const upstream = await fetch(`${target}/v1${req.url}`, {
            method: req.method,
            headers: {
              accept: req.headers.accept || "*/*",
              ...(req.headers["content-type"]
                ? { "content-type": req.headers["content-type"] }
                : {}),
              ...(token ? { authorization: `Bearer ${token}` } : {}),
            },
            body:
              req.method === "GET" || req.method === "HEAD"
                ? undefined
                : Buffer.concat(chunks),
          });
          res.writeHead(upstream.status, {
            "content-type":
              upstream.headers.get("content-type") || "application/json",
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
        } catch (error) {
          res.writeHead(502, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: { message: error.message } }));
        }
      });
    },
  };
}
