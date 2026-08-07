# Agent OS dashboard

Run the backend at `http://127.0.0.1:8000`, then start the dashboard:

```bash
npm install
npm run dev
```

Vite proxies `/chat`, `/health`, `/tools`, and `/memory` to the local backend during development. The application uses a stable session identifier per browser load and never exposes backend implementation details in the interface.
