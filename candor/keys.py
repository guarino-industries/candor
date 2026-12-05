"""Signing keys for Candor's source ledger: made by Candor itself, rotated, and checked with
public keys only.

A signer is one account (for the CHF programme: blindbroker and candor). Each signer keeps a key
folder, readable by that account only (mode 700), holding:

  keyring.json   the public record: every key the signer has had, oldest first. Each key names the
                 one before it and carries a hand-over signature made with that earlier key over the
                 new key's id, public key and dates, so the chain from the first key to the current one
                 can be checked by anyone with the keyring alone. The first key signs itself.
  current.key    the current private key (32 raw bytes, mode 600). Nothing else private is kept: when
                 a key is replaced, its private key file is overwritten and removed, so a key stolen
                 later cannot sign for the past.

Keys are Ed25519 (the `cryptography` package), made from the operating system's random source. They
are never typed, shown or sent. `sign` accepts only SHA-256 digests (64 hex characters) to sign, so
the signer never parses a ledger and a caller cannot make it sign anything else; it rotates first when
the current key is older than the keyring's max_age_days.

What this protects: a ledger signed by every required signer cannot be changed or extended, and an
unsigned tail cannot pass as signed, by anyone who cannot use those accounts. What it does not: an
account that can read a signer's key folder (root, or the signer's own user) can sign; rotation limits
how long a stolen key works, it does not prevent the theft. MIT License, Guarino Industries LLC.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import stat

KEYRING = "keyring.json"
CURRENT = "current.key"
NEXT = "next.key"
HEX64 = re.compile(r"[0-9a-f]{64}")
DEFAULT_MAX_AGE_DAYS = 30


class KeyError_(Exception):
    """A key folder or keyring problem; the message says what."""


def _ed():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
        from cryptography.hazmat.primitives import serialization
        from cryptography.exceptions import InvalidSignature
    except ImportError:
        raise KeyError_("signing needs the 'cryptography' package (pip install cryptography)") from None
    return ed25519, serialization, InvalidSignature


def _now():
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _handover_body(rec):
    return _canon({k: rec[k] for k in ("signer", "kid", "pub", "created", "prev_kid")})


def _pub_hex(priv):
    ed25519, ser, _ = _ed()
    return priv.public_key().public_bytes(encoding=ser.Encoding.Raw, format=ser.PublicFormat.Raw).hex()


def _priv_bytes(priv):
    ed25519, ser, _ = _ed()
    return priv.private_bytes(encoding=ser.Encoding.Raw, format=ser.PrivateFormat.Raw,
                              encryption_algorithm=ser.NoEncryption())


def _check_dir(d):
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise KeyError_(f"{d} is not a plain folder")
    if st.st_uid != os.geteuid():
        raise KeyError_(f"{d} belongs to another account; run as the signer's own account")
    if st.st_mode & 0o077:
        raise KeyError_(f"{d} can be reached by other accounts; run: chmod 700 {d}")


def _write_private(path, data):
    tmp = path + ".new"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _destroy(path):
    """Overwrite and remove a private key file (best effort on journaling and copy-on-write disks)."""
    if not os.path.lexists(path):
        return
    try:
        size = os.path.getsize(path)
        with open(path, "r+b") as fh:
            fh.write(os.urandom(max(size, 32)))
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        os.unlink(path)


def _write_keyring(d, ring):
    p = os.path.join(d, KEYRING)
    tmp = p + ".new"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        json.dump(ring, fh, indent=1, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def load_keyring(path):
    """Read and check a public keyring (a keyring.json, or a copy of one anywhere). Returns it.
    Checks: the form, one signer, ids in order, each key's hand-over signature by the key before it
    (the first by itself), and at most the last key not retired."""
    ed25519, ser, Invalid = _ed()
    try:
        ring = json.load(open(path, encoding="ascii"))
    except (OSError, ValueError) as e:
        raise KeyError_(f"cannot read the keyring {path}: {e}") from None
    if not isinstance(ring, dict) or not isinstance(ring.get("keys"), list) or not ring["keys"]:
        raise KeyError_(f"{path}: not a keyring")
    signer = ring.get("signer")
    if not isinstance(signer, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", signer):
        raise KeyError_(f"{path}: bad signer name")
    prev = None
    for n, k in enumerate(ring["keys"], 1):
        if not isinstance(k, dict) or k.get("signer") != signer or k.get("kid") != n:
            raise KeyError_(f"{path}: key {n} is not in order or names another signer")
        if not isinstance(k.get("pub"), str) or not re.fullmatch(r"[0-9a-f]{64}", k["pub"]):
            raise KeyError_(f"{path}: key {n} has no public key")
        if k.get("prev_kid") != (prev["kid"] if prev else None):
            raise KeyError_(f"{path}: key {n} does not name the key before it")
        by = prev or k
        try:
            ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(by["pub"])).verify(
                bytes.fromhex(str(k.get("handover", ""))), _handover_body(k))
        except (Invalid, ValueError):
            raise KeyError_(f"{path}: the hand-over of key {n} is not signed by "
                            + ("the key before it" if prev else "itself")) from None
        if n < len(ring["keys"]) and not k.get("retired"):
            raise KeyError_(f"{path}: key {n} was replaced but is not marked retired")
        prev = k
    return ring


def init(d, signer, max_age_days=DEFAULT_MAX_AGE_DAYS):
    """Make a new signer: its first key, self-signed. The folder must exist, be the caller's own, mode 700,
    and hold no keyring yet."""
    ed25519, ser, _ = _ed()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", signer or ""):
        raise KeyError_("a signer name is lower-case letters, digits, '-' or '_', up to 32")
    if not isinstance(max_age_days, int) or not 1 <= max_age_days <= 3650:
        raise KeyError_("max_age_days must be a whole number from 1 to 3650")
    _check_dir(d)
    if os.path.lexists(os.path.join(d, KEYRING)) or os.path.lexists(os.path.join(d, CURRENT)):
        raise KeyError_(f"{d} already holds a key; use rotate")
    priv = ed25519.Ed25519PrivateKey.generate()
    rec = {"signer": signer, "kid": 1, "pub": _pub_hex(priv), "created": _iso(_now()), "prev_kid": None}
    rec["handover"] = priv.sign(_handover_body(rec)).hex()
    _write_private(os.path.join(d, CURRENT), _priv_bytes(priv))
    _write_keyring(d, {"signer": signer, "max_age_days": max_age_days, "keys": [rec]})
    return rec


def _current(d):
    ed25519, ser, _ = _ed()
    _check_dir(d)
    ring = load_keyring(os.path.join(d, KEYRING))
    nxt = os.path.join(d, NEXT)
    if os.path.lexists(nxt):     # a rotation was cut off: finish it only if the new key is the keyring's current
        if _pub_hex(ed25519.Ed25519PrivateKey.from_private_bytes(open(nxt, "rb").read())) == ring["keys"][-1]["pub"]:
            _finish_rotation(d)
        else:                    # cut off before the keyring named it: the old key is still current
            _destroy(nxt)
    p = os.path.join(d, CURRENT)
    st = os.lstat(p) if os.path.lexists(p) else None
    if st is None or not stat.S_ISREG(st.st_mode) or st.st_mode & 0o077:
        raise KeyError_(f"{p} is missing, not a plain file, or readable by others")
    priv = ed25519.Ed25519PrivateKey.from_private_bytes(open(p, "rb").read())
    if _pub_hex(priv) != ring["keys"][-1]["pub"]:
        raise KeyError_(f"{p} is not the private half of the keyring's current key")
    return ring, priv


def rotate(d, if_older_than_days=None):
    """Replace the current key with a new one, signed over by the old; retire and destroy the old private
    key. With if_older_than_days, rotate only when the current key is at least that old. Returns the new
    key record, or None when no rotation was due."""
    ed25519, ser, _ = _ed()
    ring, old = _current(d)
    cur = ring["keys"][-1]
    if if_older_than_days is not None:
        age = _now() - _dt.datetime.strptime(cur["created"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
        if age < _dt.timedelta(days=if_older_than_days):
            return None
    new = ed25519.Ed25519PrivateKey.generate()
    rec = {"signer": ring["signer"], "kid": cur["kid"] + 1, "pub": _pub_hex(new), "created": _iso(_now()),
           "prev_kid": cur["kid"]}
    rec["handover"] = old.sign(_handover_body(rec)).hex()
    cur["retired"] = rec["created"]
    ring["keys"].append(rec)
    # order matters: the new private key is on disk before the keyring names it, and the old one is
    # destroyed only after the keyring that retires it is written
    newp = os.path.join(d, NEXT)
    _write_private(newp, _priv_bytes(new))
    _write_keyring(d, ring)
    _finish_rotation(d)
    return rec


def _finish_rotation(d):
    """Overwrite and remove the old private key, then put the new one in its place. Also run on load,
    so a rotation cut off at any point completes the next time the key is used."""
    newp, curp = os.path.join(d, NEXT), os.path.join(d, CURRENT)
    if os.path.lexists(newp):
        _destroy(curp)
        os.replace(newp, curp)


def sign(d, digests):
    """Sign SHA-256 digests (64 lower-case hex each) with the current key, rotating first when the key is
    older than the keyring's max_age_days. Returns [{signer, kid, digest, sig}]."""
    bad = [x for x in digests if not isinstance(x, str) or not HEX64.fullmatch(x)]
    if bad or not digests:
        raise KeyError_("sign takes one or more SHA-256 digests, 64 lower-case hex characters each")
    ring = load_keyring(os.path.join(d, KEYRING))
    rotate(d, if_older_than_days=ring.get("max_age_days", DEFAULT_MAX_AGE_DAYS))
    ring, priv = _current(d)
    cur = ring["keys"][-1]
    return [{"signer": ring["signer"], "kid": cur["kid"], "digest": x, "sig": priv.sign(bytes.fromhex(x)).hex()}
            for x in digests]


def verify(ring, sig):
    """Check one signature record against a checked public keyring. Returns None when it is good, else
    the reason. A signature by a retired key is good only if made before that key's retirement cannot be
    told from the signature itself; callers that need it compare the ledger's own times."""
    ed25519, ser, Invalid = _ed()
    if not isinstance(sig, dict) or sig.get("signer") != ring["signer"]:
        return "not this signer's signature"
    kid = sig.get("kid")
    if not isinstance(kid, int) or isinstance(kid, bool) or not 1 <= kid <= len(ring["keys"]):
        return "names no key of this signer"
    d = sig.get("digest")
    if not isinstance(d, str) or not HEX64.fullmatch(d):
        return "no digest"
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(ring["keys"][kid - 1]["pub"])).verify(
            bytes.fromhex(str(sig.get("sig", ""))), bytes.fromhex(d))
    except (Invalid, ValueError):
        return "the signature does not verify"
    return None


def status(d):
    ring = load_keyring(os.path.join(d, KEYRING))
    cur = ring["keys"][-1]
    return {"signer": ring["signer"], "keys": len(ring["keys"]), "current_kid": cur["kid"],
            "current_created": cur["created"], "max_age_days": ring.get("max_age_days"),
            "current_pub": cur["pub"]}
