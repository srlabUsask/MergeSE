// Talking to the server. Every request goes through here, so sign-in, errors and
// retries behave the same everywhere.
import { access } from "./access.js";
import { inPageWords } from "./words.js";

export class ApiError extends Error {
  constructor(message, { status = 0, hint, field, index, retryAfter } = {}) {
    super(message);
    Object.assign(this, { status, hint, field, index, retryAfter });
  }
}

const OFFLINE = "The MergeSE server cannot be reached.";
const offline = () => new ApiError(OFFLINE, { hint: "Check your connection and try again." });
const foreign = () => new ApiError(OFFLINE, { hint: "Something else answered instead, such as the sign-in page of your network." });

function toError(status, data, headers) {
  const fallback = status === 413 ? "This file is larger than the server accepts."
    : status === 429 ? "Too many requests at once. Try again in a moment."
      : status >= 500 ? "The server ran into a problem. Your files are safe; try again in a minute."
        : `The server refused this request (${status}).`;
  return new ApiError(inPageWords(data && data.error) || fallback, {
    status, hint: inPageWords(data && data.hint), field: data && data.field, index: data && data.index,
    retryAfter: Number(headers.get("Retry-After")) || undefined,
  });
}

/** The server does not take this key or token. A 403 without a hint comes from something in between, such as a firewall. */
const isRefused = (err) => access.required && (err.status === 401 || (err.status === 403 && Boolean(err.hint)));

/**
 * Wait until we are signed in. A "list" waits as long as that takes. What a "form" starts waits for somebody to pass the
 * check, but not for a server that is away. A "dialog" covers the check, so what it asks for does not wait for that
 * either, and the dialog can say why.
 */
const untilSignedIn = (ready, who) => (who === "list" ? ready : Promise.race([ready, access.held(who === "dialog").then(() => {
  throw access.away ? offline() : new ApiError(`${access.wants} at the top of the page first.`, { status: 401 });
})]));

/** Sign in again when the server refuses an `identity`. What a dialog does in the workspace of a key is not repeated in another one. */
async function signInAgain(identity, err, who) {
  const ready = access.renew(identity, err);
  if (who === "dialog" && /^Bearer mse_live_/.test(identity.Authorization)) throw err;
  await untilSignedIn(ready, who);
}

/**
 * JSON request. Options: method, body (object), signal, open = the same for everybody, so do not wait for sign-in, and
 * wanted = is it still to be sent? That can change while it waits for the sign-in.
 */
export async function api(path, { method = "GET", body, signal, open = false, text = false, wanted = () => true } = {}, retried = false) {
  const who = method === "GET" ? "list" : /^\/api\/(merge|evaluate|inspect)$/.test(path) ? "form" : "dialog";
  if (!open) await untilSignedIn(access.ready(), who);
  if (!wanted()) throw new DOMException("cancelled", "AbortError");
  const identity = open ? {} : access.headers();
  let res;
  try {
    res = await fetch(path, {
      method, signal, cache: "no-store", credentials: "omit",
      headers: { ...identity, ...(body ? { "Content-Type": "application/json" } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw offline();
  }
  if (res.ok && text) return res.text();
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err = toError(res.status, data, res.headers);
    if (open || retried || !isRefused(err)) throw err;
    await signInAgain(identity, err, who);
    return api(path, { method, body, signal, open, text, wanted }, true);
  }
  if (data === null) throw foreign();
  if (method !== "GET") access.worked();
  return data;
}

/** Delete something. If it is gone already, there is nothing to do. */
export const remove = (path) => api(path, { method: "DELETE" }).catch((err) => { if (err.status !== 404) throw err; });

/** Upload with progress. Returns {done: Promise, cancel()}. */
export function upload(path, form, onProgress) {
  let xhr = null;
  let cancelled = false;
  const send = (identity) => new Promise((resolve, reject) => {
    if (cancelled) { reject(new DOMException("cancelled", "AbortError")); return; }
    xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    for (const [k, v] of Object.entries(identity)) xhr.setRequestHeader(k, v);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded, e.total); };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* not JSON, handled by toError */ }
      if (xhr.status >= 200 && xhr.status < 300 && data) { access.worked(); resolve(data); }
      else reject(xhr.status < 300 ? foreign() : toError(xhr.status, data, { get: (n) => xhr.getResponseHeader(n) }));
    };
    xhr.onerror = () => reject(new ApiError("The upload was interrupted.", { hint: "Check your connection and try again. If that does not help, choose the files again." }));
    xhr.onabort = () => reject(new DOMException("cancelled", "AbortError"));
    xhr.send(form);
  });
  const run = async () => {
    await untilSignedIn(access.ready(), "dialog");
    const identity = access.headers();
    try {
      return await send(identity);
    } catch (err) {
      if (!isRefused(err)) throw err;
      await signInAgain(identity, err, "dialog");
      return send(access.headers());
    }
  };
  return { done: run(), cancel: () => { cancelled = true; if (xhr) xhr.abort(); } };
}

/** Start a browser download of a finished job. The link works for six hours, so that a broken download can go on. */
export async function download(jobId) {
  const { url } = await api(`/api/jobs/${encodeURIComponent(jobId)}/download-ticket`, { method: "POST" });
  const a = document.createElement("a");
  a.href = url;
  a.download = "";
  document.body.append(a);
  a.click();
  a.remove();
}
