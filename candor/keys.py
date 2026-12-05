"""Signing keys for Candor's source ledger: made by Candor itself, rotated, and checked with
public keys only.

A signer is one account (for the CHF programme: blindbroker and candor). Each signer keeps a key
folder, reachable by that account only (mode 700), holding:

  keyring.json   the public record: every key the signer has had, oldest first. Each key names the
                 one before it and carries a hand-over signature made with that earlier key over the
                 new key's signer, id, public key, creation time and the signer's maximum key age, so the
                 chain from the first key to the current one can be checked with the keyring alone. The
                 first key signs itself. A key's retirement time is the creation time of the key after it,
                 which that key's hand-over covers.
  current.key    the current private key (32 raw bytes, mode 600). Nothing else private is kept: when a
                 key is replaced, its private key file is overwritten and removed.
  lock           taken for every operation, so two runs at once cannot rotate twice or lose a key.

Keys are Ed25519 (the `cryptography` package), made from the operating system's random source. They
are never typed, shown or sent. `sign` accepts only SHA-256 digests (64 hex characters), signs each
together with the signer's name, the key id and the signer's own clock time, and rotates first when the
current key is older than the signer's maximum age. A signature dated at or after its key's retirement,
or before its key was made, does not verify.

What this protects, and what it does not:
- a ledger signed by every required signer cannot be changed, or extended unsigned, by anyone who cannot
  have those signers sign;
- an account that can read a signer's key folder (that signer, or root), or that may run the signer's
  `sign` command (for example through sudo), can obtain that signer's signature on any digest; two
  signers protect only if no single account can do this for both;
- a stolen key can no longer sign with a time after its retirement, but it can sign with an earlier
  time: rotation alone does not stop a thief who backdates. Requiring every signer, and comparing
  against published anchors (verify --anchor), does;
- keyrings prove nothing about who owns them, or about being up to date: pin each signer's history
  (verify --pin, as 'keys status' prints it) from a place you trust. A pin at key KID fixes the retirement
  of every key before KID, not of KID itself or any later key: a thief holding key KID can fork the
  keyring to a key of their own that is never retired. Refresh pins after every rotation.
MIT License, Guarino Industries LLC.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import stat

KEYRING = "keyring.json"
CURRENT = "current.key"
NEXT = "next.key"
LOCK = "lock"
HEX64 = re.compile(r"[0-9a-f]{64}")
SIG128 = re.compile(r"[0-9a-f]{128}")
SIGNER = re.compile(r"[a-z][a-z0-9_-]{0,31}")
DEFAULT_MAX_AGE_DAYS = 30
TFMT = "%Y-%m-%dT%H:%M:%SZ"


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
    return t.strftime(TFMT)


def _parse(s):
    try:
        return _dt.datetime.strptime(s, TFMT).replace(tzinfo=_dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _handover_body(rec):
    return _canon({k: rec.get(k) for k in ("signer", "kid", "pub", "created", "prev_kid", "max_age_days")})


def _sig_body(signer, kid, digest, signed_utc):
    return _canon({"what": "candor-ledger-signature", "signer": signer, "kid": kid, "digest": digest,
                   "signed_utc": signed_utc})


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


@contextlib.contextmanager
def _locked(d):
    """Hold the key folder's lock (fcntl), so concurrent runs take turns."""
    import fcntl
    _check_dir(d)
    p = os.path.join(d, LOCK)
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError as e:
        raise KeyError_(f"cannot open the lock {p} (a link, or not a plain file?): {e}") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _plain_or_absent(p):
    """True if p does not exist; False if it is a plain file; raises if it is anything else (a link)."""
    if not os.path.lexists(p):
        return True
    st = os.lstat(p)
    if not stat.S_ISREG(st.st_mode):
        raise KeyError_(f"{p} is not a plain file; remove it by hand")
    return False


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
    """Overwrite and remove a private key file (best effort on journaling and copy-on-write disks). A link
    is removed without writing through it."""
    if not os.path.lexists(path):
        return
    if stat.S_ISREG(os.lstat(path).st_mode):
        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            st = os.fstat(fd)          # checked on the open file itself, so no swap between check and write
            if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:   # a hard-linked file is never overwritten
                os.write(fd, os.urandom(max(st.st_size, 32)))
                os.fsync(fd)
        finally:
            os.close(fd)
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
    Checks: the form, one signer, ids in order, each key's hand-over signature by the key before it (the
    first by itself), creation times in order. Retirement times are taken from the next key's creation
    time (signed), never from a stored field."""
    ed25519, ser, Invalid = _ed()
    try:
        ring = json.load(open(path, encoding="ascii"))
    except (OSError, ValueError, RecursionError) as e:
        raise KeyError_(f"cannot read the keyring {path}: {e}") from None
    if not isinstance(ring, dict) or not isinstance(ring.get("keys"), list) or not ring["keys"]:
        raise KeyError_(f"{path}: not a keyring")
    signer = ring.get("signer")
    if not isinstance(signer, str) or not SIGNER.fullmatch(signer):
        raise KeyError_(f"{path}: bad signer name")
    prev = None
    for n, k in enumerate(ring["keys"], 1):
        if not isinstance(k, dict) or k.get("signer") != signer or k.get("kid") != n:
            raise KeyError_(f"{path}: key {n} is not in order or names another signer")
        if not isinstance(k.get("pub"), str) or not HEX64.fullmatch(k["pub"]):
            raise KeyError_(f"{path}: key {n} has no public key")
        if k.get("prev_kid") != (prev["kid"] if prev else None):
            raise KeyError_(f"{path}: key {n} does not name the key before it")
        mad = k.get("max_age_days")
        if not isinstance(mad, int) or isinstance(mad, bool) or not 1 <= mad <= 3650:
            raise KeyError_(f"{path}: key {n} has no valid max_age_days")
        if _parse(k.get("created")) is None or (prev and _parse(k["created"]) < _parse(prev["created"])):
            raise KeyError_(f"{path}: key {n} has no valid creation time, or one before the key it replaces")
        by = prev or k
        try:
            ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(by["pub"])).verify(
                bytes.fromhex(str(k.get("handover", ""))), _handover_body(k))
        except (Invalid, ValueError):
            raise KeyError_(f"{path}: the hand-over of key {n} is not signed by "
                            + ("the key before it" if prev else "itself")) from None
        prev = k
    top = ring.get("max_age_days")
    if not isinstance(top, int) or isinstance(top, bool) or top != ring["keys"][-1]["max_age_days"]:
        raise KeyError_(f"{path}: the keyring's max_age_days differs from its current key's (signed) value")
    return ring


def init(d, signer, max_age_days=DEFAULT_MAX_AGE_DAYS):
    """Make a new signer: its first key, self-signed. The folder must exist, be the caller's own, mode
    700, and hold no keyring yet."""
    ed25519, ser, _ = _ed()
    if not isinstance(signer, str) or not SIGNER.fullmatch(signer):
        raise KeyError_("a signer name is lower-case letters, digits, '-' or '_', up to 32")
    if not isinstance(max_age_days, int) or isinstance(max_age_days, bool) or not 1 <= max_age_days <= 3650:
        raise KeyError_("max_age_days must be a whole number from 1 to 3650")
    with _locked(d):
        for name in (KEYRING, CURRENT, NEXT):
            if os.path.lexists(os.path.join(d, name)):
                raise KeyError_(f"{d} already holds a key; use rotate")
        priv = ed25519.Ed25519PrivateKey.generate()
        rec = {"signer": signer, "kid": 1, "pub": _pub_hex(priv), "created": _iso(_now()), "prev_kid": None,
               "max_age_days": max_age_days}
        rec["handover"] = priv.sign(_handover_body(rec)).hex()
        _write_private(os.path.join(d, CURRENT), _priv_bytes(priv))
        _write_keyring(d, {"signer": signer, "max_age_days": max_age_days, "keys": [rec]})
        return rec


def _current(d):
    """Under the lock: the checked keyring and the current private key, finishing or undoing a rotation
    that was cut off."""
    ed25519, ser, _ = _ed()
    ring = load_keyring(os.path.join(d, KEYRING))
    nxt = os.path.join(d, NEXT)
    if not _plain_or_absent(nxt):
        try:
            nk = ed25519.Ed25519PrivateKey.from_private_bytes(open(nxt, "rb").read())
            matches = _pub_hex(nk) == ring["keys"][-1]["pub"]
        except ValueError:
            matches = False
        if matches:
            _finish_rotation(d)
        else:                    # cut off before the keyring named it: the old key is still current
            _destroy(nxt)
    p = os.path.join(d, CURRENT)
    if _plain_or_absent(p) or os.lstat(p).st_mode & 0o077 or os.lstat(p).st_nlink != 1:
        raise KeyError_(f"{p} is missing, readable by others, or hard-linked elsewhere (a second name would keep "
                        "the private key after rotation)")
    try:
        priv = ed25519.Ed25519PrivateKey.from_private_bytes(open(p, "rb").read())
    except ValueError:
        raise KeyError_(f"{p} is not a private key") from None
    if _pub_hex(priv) != ring["keys"][-1]["pub"]:
        raise KeyError_(f"{p} is not the private half of the keyring's current key")
    return ring, priv


def _rotate_locked(d, if_older_than_days=None, max_age_days=None):
    ed25519, ser, _ = _ed()
    ring, old = _current(d)
    cur = ring["keys"][-1]
    if if_older_than_days is not None and _now() - _parse(cur["created"]) < _dt.timedelta(days=if_older_than_days):
        return None
    mad = cur["max_age_days"] if max_age_days is None else max_age_days
    new = ed25519.Ed25519PrivateKey.generate()
    # one second after both the clock and the old key's creation: every signature the old key made (all
    # under this lock, at or before now) is then dated before its retirement
    created = max(_now(), _parse(cur["created"])) + _dt.timedelta(seconds=1)
    rec = {"signer": ring["signer"], "kid": cur["kid"] + 1, "pub": _pub_hex(new), "created": _iso(created),
           "prev_kid": cur["kid"], "max_age_days": mad}
    rec["handover"] = old.sign(_handover_body(rec)).hex()
    ring["keys"].append(rec)
    ring["max_age_days"] = mad
    # order matters: the new private key is on disk before the keyring names it, and the old one is
    # destroyed only after the keyring naming the new one is written
    _plain_or_absent(os.path.join(d, NEXT))
    _write_private(os.path.join(d, NEXT), _priv_bytes(new))
    _write_keyring(d, ring)
    _finish_rotation(d)
    return rec


def rotate(d, if_older_than_days=None):
    """Replace the current key with a new one, signed over by the old; destroy the old private key. With
    if_older_than_days, rotate only when the current key is at least that old. Returns the new key
    record, or None when no rotation was due."""
    with _locked(d):
        return _rotate_locked(d, if_older_than_days)


def _finish_rotation(d):
    """Overwrite and remove the old private key, then put the new one in its place."""
    newp, curp = os.path.join(d, NEXT), os.path.join(d, CURRENT)
    if os.path.lexists(newp):
        _destroy(curp)
        os.replace(newp, curp)


def sign(d, digests):
    """Sign SHA-256 digests (64 lower-case hex each) with the current key, rotating first when the key is
    older than the signer's maximum age. Returns [{signer, kid, digest, signed_utc, sig}]."""
    bad = [x for x in digests if not isinstance(x, str) or not HEX64.fullmatch(x)]
    if bad or not digests:
        raise KeyError_("sign takes one or more SHA-256 digests, 64 lower-case hex characters each")
    with _locked(d):
        ring, _ = _current(d)
        _rotate_locked(d, if_older_than_days=ring["keys"][-1]["max_age_days"])
        ring, priv = _current(d)
        cur = ring["keys"][-1]
        t = _iso(max(_now(), _parse(cur["created"])))
        return [{"signer": ring["signer"], "kid": cur["kid"], "digest": x, "signed_utc": t,
                 "sig": priv.sign(_sig_body(ring["signer"], cur["kid"], x, t)).hex()} for x in digests]


def verify(ring, sig):
    """Check one signature record against a checked public keyring. Returns None when it is good, else the
    reason. A signature dated before its key was made, or at or after the key's retirement (the next
    key's creation time), does not verify."""
    ed25519, ser, Invalid = _ed()
    if not isinstance(sig, dict) or sig.get("signer") != ring["signer"]:
        return "not this signer's signature"
    kid = sig.get("kid")
    if not isinstance(kid, int) or isinstance(kid, bool) or not 1 <= kid <= len(ring["keys"]):
        return "names no key of this signer"
    d = sig.get("digest")
    if not isinstance(d, str) or not HEX64.fullmatch(d):
        return "no digest"
    t = _parse(sig.get("signed_utc"))
    k = ring["keys"][kid - 1]
    if t is None or t < _parse(k["created"]):
        return "no signing time, or one before the key was made"
    if kid < len(ring["keys"]) and t >= _parse(ring["keys"][kid]["created"]):
        return f"signed with key {kid} after it was retired"
    s = sig.get("sig")
    if not isinstance(s, str) or not SIG128.fullmatch(s):
        return "no signature"
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(k["pub"])).verify(
            bytes.fromhex(s), _sig_body(ring["signer"], kid, d, sig["signed_utc"]))
    except (Invalid, ValueError):
        return "the signature does not verify"
    return None


def prefix_hash(ring, kid):
    """SHA-256 of the keyring's key records 1 to kid, every field included (public keys, creation times,
    hand-overs). A pin of this hash fixes the history up to that key, so a keyring cut back before it, or
    forked and re-dated with a key older than it, does not match. Key kid's own retirement is in the record
    after it, which the pin does not cover."""
    return __import__("hashlib").sha256(_canon(ring["keys"][:kid])).hexdigest()


def status(d):
    ring = load_keyring(os.path.join(d, KEYRING))
    cur = ring["keys"][-1]
    ph = prefix_hash(ring, cur["kid"])
    return {"signer": ring["signer"], "keys": len(ring["keys"]), "current_kid": cur["kid"],
            "current_created": cur["created"], "max_age_days": cur["max_age_days"], "current_pub": cur["pub"],
            "first_pub": ring["keys"][0]["pub"], "prefix_hash": ph,
            "pin": f"{ring['signer']}={ring['keys'][0]['pub']},{cur['kid']}:{ph}"}
