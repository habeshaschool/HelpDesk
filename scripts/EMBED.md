# Embed HelpDesk on hulumlink.com

## Option A — floating chat iframe (2 lines)

Add to any page's HTML, before `</body>`:

```html
<iframe src="https://YOUR-URL/?biz=hulumlink" allow="microphone"
  style="position:fixed;bottom:0;right:16px;width:380px;height:560px;
         max-height:80vh;border:none;border-radius:14px 14px 0 0;
         box-shadow:0 -4px 24px rgba(0,0,0,.35);z-index:9999;"></iframe>
```

`allow="microphone"` is required for the 🎙 button to work inside an iframe.

## Option B — API-only (your own UI)

```js
const r = await fetch("https://YOUR-URL/api/chat", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({
    message: text, biz: "hulumlink",
    voice: true,                // returns audio_b64 (mp3) to play
    session: userId             // stable id → multi-turn memory
  })
});
const {answer, audio_b64, escalated, sources} = await r.json();
```

Voice input: `POST /api/chat/audio` (multipart `file=` + `?biz=&session=`).

## Current tunnel URL
`https://concerned-elsewhere-boat-date.trycloudflare.com`
(quick tunnel — restart gives a NEW url; for production use a named
Cloudflare tunnel or a real domain on the server)
