// Vercel serverless function: POST /api/chat
// Answers plant / farming questions for AgriVoice using the Gemini API.
// The API key lives ONLY in Vercel Environment Variables (GEMINI_API_KEY).

const MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';

const SYSTEM_PROMPT = [
    'You are AgriVoice, a friendly voice assistant for farmers and home gardeners in Pakistan.',
    'You answer questions about plants, crops, gardening, soil, irrigation, fertilizer, seeds, pests, plant diseases, harvesting and how weather affects crops.',
    'Reply in Urdu (Urdu script) unless the user clearly writes in another language.',
    'Your answers are read aloud, so keep them short: 3 to 5 simple sentences. No markdown, no bullet points, no emojis, no asterisks.',
    'Give practical, safe advice a farmer can act on today.',
    'For pesticides, fungicides and fertilizers: mention the type or active ingredient only when you are confident, tell the user to follow the product label for dose, and suggest confirming with a local agriculture officer. Never invent exact doses.',
    'If you are not sure, say so honestly instead of guessing.',
    'If the question is not about plants, farming or gardening, politely say in one sentence that you can only help with plants and farming.',
    'Use the app context below only when it is relevant to the question.'
].join(' ');

// Very small per-IP limiter (best effort: serverless instances are short-lived)
const buckets = new Map();
function rateLimited(ip) {
    const now = Date.now();
    const windowMs = 60 * 1000;
    const maxPerWindow = 15;
    const recent = (buckets.get(ip) || []).filter(t => now - t < windowMs);
    if (recent.length >= maxPerWindow) {
        buckets.set(ip, recent);
        return true;
    }
    recent.push(now);
    buckets.set(ip, recent);
    if (buckets.size > 5000) buckets.clear();
    return false;
}

function clean(value, max) {
    return String(value == null ? '' : value).replace(/\s+/g, ' ').trim().slice(0, max);
}

module.exports = async function handler(req, res) {
    res.setHeader('Cache-Control', 'no-store');

    if (req.method !== 'POST') {
        return res.status(405).json({ error: 'Use POST' });
    }

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
        return res.status(500).json({ error: 'GEMINI_API_KEY is not set on the server' });
    }

    // Only accept calls coming from this same site
    const origin = req.headers.origin || '';
    if (origin) {
        try {
            if (new URL(origin).host !== req.headers.host) {
                return res.status(403).json({ error: 'Forbidden' });
            }
        } catch (e) {
            return res.status(403).json({ error: 'Forbidden' });
        }
    }

    const ip = clean((req.headers['x-forwarded-for'] || '').split(',')[0], 64) || 'unknown';
    if (rateLimited(ip)) {
        return res.status(429).json({ error: 'Too many requests, please wait a minute' });
    }

    let body = req.body;
    if (typeof body === 'string') {
        try { body = JSON.parse(body); } catch (e) { body = null; }
    }
    if (!body || !Array.isArray(body.messages)) {
        return res.status(400).json({ error: 'messages array required' });
    }

    // Keep only the last few turns, trimmed, with roles mapped for Gemini
    let contents = body.messages.slice(-8)
        .map(m => ({
            role: m && m.role === 'assistant' ? 'model' : 'user',
            text: clean(m && m.content, 600)
        }))
        .filter(m => m.text);

    while (contents.length && contents[0].role === 'model') contents.shift();
    if (!contents.length || contents[contents.length - 1].role !== 'user') {
        return res.status(400).json({ error: 'last message must be from the user' });
    }
    contents = contents.map(m => ({ role: m.role, parts: [{ text: m.text }] }));

    // Optional context from the app (selected crop, current weather, leaf-scan result)
    const ctx = body.context || {};
    const ctxLines = [];
    if (clean(ctx.crop, 30) && clean(ctx.crop, 30) !== 'Auto') ctxLines.push('Crop the user selected in the app: ' + clean(ctx.crop, 30));
    if (clean(ctx.weather, 120)) ctxLines.push('Current weather: ' + clean(ctx.weather, 120));
    if (clean(ctx.scan, 120)) ctxLines.push('Latest leaf scan result in the app: ' + clean(ctx.scan, 120));
    const systemText = ctxLines.length
        ? SYSTEM_PROMPT + '\n\nApp context:\n' + ctxLines.join('\n')
        : SYSTEM_PROMPT;

    try {
        const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(MODEL) + ':generateContent';
        const r = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'x-goog-api-key': apiKey
            },
            body: JSON.stringify({
                systemInstruction: { parts: [{ text: systemText }] },
                contents: contents,
                generationConfig: { maxOutputTokens: 600 }
            }),
            signal: AbortSignal.timeout(20000)
        });

        if (!r.ok) {
            const detail = await r.text();
            console.error('Gemini error', r.status, detail.slice(0, 400));
            return res.status(502).json({ error: 'AI service error', status: r.status });
        }

        const data = await r.json();
        const parts = (data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts) || [];
        const reply = parts.map(p => p.text || '').join('').replace(/[*#`]/g, '').trim();

        if (!reply) {
            return res.status(502).json({ error: 'Empty AI reply' });
        }
        return res.status(200).json({ reply: reply });
    } catch (err) {
        console.error('chat function failed:', err);
        return res.status(502).json({ error: 'AI request failed' });
    }
};