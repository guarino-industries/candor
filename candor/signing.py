"""Signatures over Candor's source ledger, by one or more signer accounts (see candor/keys.py).

A signature covers the ledger up to a line: it signs the SHA-256 of
{"ledger": "candor-sources", "lines": n, "head": <chain head after line n>}, so it vouches for every
line up to n through the hash chain. Signatures are kept beside the ledger in <ledger>.sigs, one JSON
record per line, appended only.

`sign_ledger` asks each signer for a signature through a command that runs as that signer's account
(for example `sudo -u blindbroker candor keys sign --dir /srv/blind/candor-keys/blindbroker`): the
command reads the digest on standard input and prints the signature records as JSON. The ledger is
never handed to the signer, only the digest.

`check_signatures` reads the ledger, the signatures and each required signer's public keyring, and
reports how far the ledger is signed by every required signer, which lines are not, and any signature
that does not verify. MIT License, Guarino Industries LLC.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

from . import keys as K


def ledger_digest(lines, head):
    body = json.dumps({"ledger": "candor-sources", "lines": lines, "head": head}, sort_keys=True,
                      separators=(",", ":")).encode("ascii")
    return hashlib.sha256(body).hexdigest()


def sigs_path(ledger_path):
    return str(ledger_path) + ".sigs"


def read_sigs(ledger_path):
    p = sigs_path(ledger_path)
    if not os.path.exists(p):
        return [], []
    out, problems = [], []
    for n, line in enumerate(open(p, encoding="ascii", errors="replace"), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except (ValueError, RecursionError):
            problems.append(f"{os.path.basename(p)} line {n}: not JSON")
            continue
        if (not isinstance(r, dict) or not isinstance(r.get("lines"), int) or isinstance(r.get("lines"), bool)
                or not isinstance(r.get("head"), str) or not isinstance(r.get("signer"), str)):
            problems.append(f"{os.path.basename(p)} line {n}: not a signature record")
            continue
        out.append(r)
    return out, problems


def sign_ledger(led, signer_cmds, run=subprocess.run):
    """Sign the ledger as it stands, once per signer command; append the records to <ledger>.sigs.
    Returns the records written. A ledger with problems is not signed."""
    if led.problems:
        raise K.KeyError_("the ledger has problems; it is not signed: " + "; ".join(led.problems[:3]))
    if not led.lines:
        raise K.KeyError_("the ledger is empty; nothing to sign")
    if not signer_cmds:
        raise K.KeyError_("give at least one signer command")
    digest = ledger_digest(led.lines, led.head)
    got = []
    for cmd in signer_cmds:
        r = run(cmd, input=(digest + "\n").encode("ascii"), capture_output=True)
        r.stdout = r.stdout.decode("utf-8", "replace") if isinstance(r.stdout, bytes) else r.stdout
        r.stderr = r.stderr.decode("utf-8", "replace") if isinstance(r.stderr, bytes) else r.stderr
        if r.returncode != 0:
            raise K.KeyError_(f"the signer command {cmd[:3]}... failed: {(r.stderr or r.stdout).strip()[:300]}")
        try:
            recs = json.loads(r.stdout)
            rec = recs[0]
        except (ValueError, IndexError, KeyError, TypeError, RecursionError):
            raise K.KeyError_("the signer command printed no signature") from None
        if not isinstance(recs, list) or len(recs) != 1 or not isinstance(rec, dict):
            raise K.KeyError_("the signer command printed something other than one signature record")
        if rec.get("digest") != digest:
            raise K.KeyError_("the signer signed something other than this ledger's digest")
        s, kid = rec.get("signer"), rec.get("kid")
        if not isinstance(s, str) or not K.SIGNER.fullmatch(s):
            raise K.KeyError_("the signer command returned no valid signer name")
        if not isinstance(kid, int) or isinstance(kid, bool) or kid < 1:
            raise K.KeyError_(f"{s}: the signer command returned no valid key id")
        if not isinstance(rec.get("sig"), str) or not K.SIG128.fullmatch(rec["sig"]):
            raise K.KeyError_(f"{s}: the signer command returned no valid signature")
        if K._parse(rec.get("signed_utc")) is None:
            raise K.KeyError_(f"{s}: the signer command returned no signing time")
        if s in [g["signer"] for g in got]:
            raise K.KeyError_(f"two signer commands signed as {s}; each signer is given once")
        got.append({"lines": led.lines, "head": led.head, "digest": digest, "signer": s, "kid": kid,
                    "sig": rec["sig"], "signed_utc": rec["signed_utc"]})
    with open(sigs_path(led.path), "a", encoding="ascii") as fh:
        for g in got:
            fh.write(json.dumps(g, sort_keys=True) + "\n")
    return got


def check_signatures(led, rings, require=None, pins=None, anchors=None):
    """rings: {signer: checked public keyring}. require: the signers that must all have signed (default:
    every ring given). Returns (signed_through, problems): the highest line count signed by every
    required signer with a good signature, and every problem found (a bad signature, a signature of a
    ledger state that is not a prefix of this ledger, an unknown signer).
    pins: {signer: [first public key, (kid, prefix hash)...]}; the first item is the first key's public key
    (64 hex), each later item a key id with keys.prefix_hash of the keyring up to that key. A keyring that
    does not match every pin is a problem and its signatures count for nothing. A first-key pin alone does
    not catch a keyring cut back to an old key, or forked from a stolen older key and re-dated; a prefix pin
    at KID does, for every key before KID. The retirement of key KID itself, and of later keys, is not
    fixed by the pin (it is recorded in the record after it): a thief holding key KID can fork the keyring
    to a key of their own that is never retired and signs anything.
    anchors: [(lines, head)] published elsewhere; this ledger must hold each (so a ledger cut back, or
    rewritten, behind an anchor is found)."""
    require = list(require or rings)
    problems = []
    rings = dict(rings)
    for s, pin in (pins or {}).items():
        pin = [pin] if isinstance(pin, str) else list(pin) if isinstance(pin, (list, tuple)) else []
        if not pin or not isinstance(pin[0], str):
            problems.append(f"{s}: an empty or malformed pin")
            rings.pop(s, None)
            continue
        if s not in rings:
            problems.append(f"{s}: pinned, but its keyring was not given")
            continue
        ring = rings[s]
        if ring["keys"][0]["pub"] != pin[0]:
            problems.append(f"{s}: the keyring's first key is not the pinned one; its signatures are not counted")
            del rings[s]
            continue
        for item in pin[1:]:
            try:
                kid, h = item
                ok = isinstance(kid, int) and not isinstance(kid, bool) and 1 <= kid <= len(ring["keys"]) and K.prefix_hash(ring, kid) == h
            except (TypeError, ValueError):
                ok = False
            if not ok:
                at = item[0] if isinstance(item, (list, tuple)) and item else "?"
                problems.append(f"{s}: the keyring does not match the pinned history up to key {at} (cut back, "
                                "forked or re-dated); its signatures are not counted")
                del rings[s]
                break
    for n, h in anchors or []:
        if not 1 <= n <= led.lines or led.heads[n - 1] != h:
            problems.append(f"anchor {n}:{h[:12]}: this ledger does not hold it (lines removed or changed)")
    missing = [s for s in require if s not in rings]
    for s in missing:
        if not any(p.startswith(s + ":") for p in problems):
            problems.append(f"{s}: required, but its keyring was not given")
    if led.problems:
        problems += ["ledger: " + p for p in led.problems]
    recs, rp = read_sigs(led.path)
    problems += rp
    best = {s: 0 for s in require}
    for r in recs:
        s = r.get("signer")
        if s not in rings:
            if s not in (pins or {}):
                problems.append(f"a signature by {s!r}, whose keyring was not given")
            continue
        n = r["lines"]
        if not 1 <= n <= led.lines or led.heads[n - 1] != r["head"]:
            problems.append(f"{s}: a signature of {n} line(s) ending {r['head'][:12]} does not match this ledger "
                            "(lines removed or changed after signing)")
            continue
        if r.get("digest") != ledger_digest(n, r["head"]):
            problems.append(f"{s}: a signature record whose digest does not fit its lines and head")
            continue
        why = K.verify(rings[s], {"signer": s, "kid": r.get("kid"), "digest": r["digest"], "sig": r.get("sig"),
                                  "signed_utc": r.get("signed_utc")})
        if why:
            problems.append(f"{s}: signature over {n} line(s): {why}")
            continue
        if s in best:
            best[s] = max(best[s], n)
    signed = min(best.values()) if best else 0
    if led.problems or missing:
        # a signature vouches for earlier lines only through an intact chain: with any chain or format
        # problem, nothing counts as signed
        signed = 0
    return signed, problems
