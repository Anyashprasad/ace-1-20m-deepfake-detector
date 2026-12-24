# ACE 2.4 frontend (historical)

Next.js 16 demo for uploading images and videos to the [ACE 2.4 backend](../ace-backend/README.md). It does not use ACE Edge.

```bash
npm ci
npm run dev           # http://localhost:3000
```

It calls `http://localhost:8000` by default. To change that, set the backend address in `.env.local`:

```bash
NEXT_PUBLIC_API_URL=https://your-backend.example
```

Before committing, run `npm run lint` and `npm run build`.
