"""patches/0600: bounded image URL retrieval with validated, pinned public addresses, for 0500's ``image_url`` parts.

Ported from upstream TensorFold 391713e (+ 05cbb54, b4042e8): ``tensorfold/vision/images_http.py`` (MIT License,
Copyright (c) 2026 TensorFold contributors), with these changes for our GLM vision (``vision_prep.load_bytes``):

- ``Policy.http`` (GLM53_TF_VISION_FETCH_HTTP=1, default 0) also takes ``http://`` URLs and any port, and
  ``Policy.private`` (GLM53_TF_VISION_FETCH_PRIVATE=1, default 0) any resolved address: both for local testing only.
  Defaults: HTTPS on port 443 to public addresses, exactly upstream's rule.
- ``image/gif`` is accepted beside JPEG / PNG / WebP (0500 decodes a GIF's first frame, as vLLM does).
- NAT64 (``64:ff9b::/96``, ``64:ff9b:1::/48``) and IPv4-compatible IPv6 addresses are refused too (they can carry a
  private IPv4 address).
- A DNS lookup waits for one of the bounded resolver slots until the deadline instead of failing at once.
- A reply that closes the connection (``Connection: close``, HTTP/1.0) is read to its end: upstream's per-read
  ``settimeout`` fails there once ``http.client`` has closed the socket (the watchdog still bounds the read).
- Messages never contain the URL (the caller's 400 goes to the client, logs are redacted by the server).

What it does (upstream's design): the URL must be ``https`` on 443 with a host, no credentials, fragment, backslash or
control characters, at most ``max_url_chars``; the host is resolved on a small bounded pool of threads and **every**
address must be public (``is_global``, not multicast / reserved / 6to4 / Teredo / IPv4-mapped, not 192.0.0.0/24, not
Azure's 168.63.129.16; this excludes private, loopback, link-local incl. 169.254.169.254, CGNAT 100.64/10 incl.
100.100.100.200 and fd00:ec2::254); the socket connects to the checked address (no second lookup a rebinding DNS
could answer differently), TLS verified for the host name; ``identity`` encoding only, a declared image type, at most
``max_bytes``; each redirect (301/302/303/307/308, at most ``max_redirects``) is checked the same way from the start;
one deadline covers every step (a watchdog closes the socket if a handshake or header read stalls).
"""

from __future__ import annotations

import http.client
import ipaddress
import queue
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote, urljoin, urlsplit

MEDIA_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP", "image/gif": "GIF"}
_DNS_SLOTS = threading.BoundedSemaphore(4)
_REDIRECTS = {301, 302, 303, 307, 308}
_SPECIAL_V4 = (ipaddress.ip_network("192.0.0.0/24"), ipaddress.ip_network("168.63.129.16/32"))
_SPECIAL_V6 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"),
               ipaddress.ip_network("::/96"))
_BLOCKED_HOSTS = {"localhost", "metadata.google.internal", "instance-data", "metadata"}
USER_AGENT = "tensorfold-glm53-vision/2"


class ImageFetchError(ValueError):
    """An invalid, inaccessible, or oversized image URL (HTTP 400; ``vision_prep`` re-raises it as VisionError)."""


@dataclass(frozen=True)
class Policy:
    http: bool = False              # GLM53_TF_VISION_FETCH_HTTP: http:// and any port (local testing)
    private: bool = False           # GLM53_TF_VISION_FETCH_PRIVATE: any address (local testing)
    max_redirects: int = 3
    max_url_chars: int = 4096


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ImageFetchError("image download timed out")
    return remaining


def public_ip(value: str) -> bool:
    """Whether ``value`` is an address a public image host may have (upstream's rule plus NAT64 / IPv4-compatible)."""

    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    if not address.is_global or address.is_multicast or address.is_reserved:
        return False
    if isinstance(address, ipaddress.IPv4Address):
        return not any(address in block for block in _SPECIAL_V4)
    if address.ipv4_mapped or address.sixtofour or address.teredo:
        return False
    return not any(address in block for block in _SPECIAL_V6)


def _resolve(host: str, port: int, deadline: float, policy: Policy) -> list[tuple]:
    """``host``'s addresses, every one checked; a stalled lookup holds one of four resolver threads at most."""

    slots = _DNS_SLOTS
    if not slots.acquire(timeout=_remaining(deadline)):
        raise ImageFetchError("image DNS resolver is busy; retry the request")
    result: queue.Queue = queue.Queue(maxsize=1)

    def resolve() -> None:
        try:
            result.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except Exception as exc:        # noqa: BLE001
            result.put(exc)
        finally:
            slots.release()

    try:
        threading.Thread(target=resolve, daemon=True, name="tf-image-dns").start()
    except RuntimeError:
        slots.release()
        raise ImageFetchError("image DNS resolver is unavailable") from None
    try:
        addresses = result.get(timeout=_remaining(deadline))
    except queue.Empty:
        raise ImageFetchError("image DNS lookup timed out") from None
    if isinstance(addresses, Exception):
        raise ImageFetchError("image host could not be resolved") from None
    if not addresses:
        raise ImageFetchError("image host could not be resolved")
    if not policy.private and any(not public_ip(item[4][0]) for item in addresses):
        raise ImageFetchError("image URLs must resolve only to public internet addresses")
    return addresses


def check_url(value: str, policy: Policy = Policy()) -> tuple[str, str, int, str]:
    """(scheme, host, port, request target) of an acceptable image URL; ImageFetchError otherwise."""

    if not isinstance(value, str) or len(value) > policy.max_url_chars or any(
            ord(char) <= 32 or ord(char) == 127 for char in value):
        raise ImageFetchError("image URL is too long or contains whitespace/control characters")
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        if scheme not in (("https", "http") if policy.http else ("https",)):
            raise ValueError
        if not parsed.hostname or parsed.fragment:
            raise ValueError
        if parsed.username is not None or parsed.password is not None or "\\" in value:
            raise ValueError
        host = parsed.hostname.encode("idna").decode("ascii")
        default = 443 if scheme == "https" else 80
        port = parsed.port if parsed.port is not None else default
        if "%" in host or (not policy.http and port != 443):
            raise ValueError
    except (ValueError, UnicodeError):
        rule = "HTTP(S)" if policy.http else "HTTPS on port 443"
        raise ImageFetchError(f"image URL must be {rule}, without credentials or a fragment") from None
    if not policy.private and host.rstrip(".").lower() in _BLOCKED_HOSTS:
        raise ImageFetchError("image URLs must use public internet hosts")
    target = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parsed.query:
        target += "?" + quote(parsed.query, safe="/%?:@!$&'()*+,;=-._~")
    return scheme, host, port, target


def _close_socket(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


def _request(scheme: str, host: str, port: int, target: str, addresses: list[tuple], max_bytes: int,
             deadline: float) -> tuple[bytes | None, str | None, str | None]:
    """One GET on the first checked address: (bytes, None, type) or (None, redirect location, None)."""

    timeout = _remaining(deadline)
    family, kind, protocol, _, address = addresses[0]
    sock = socket.socket(family, kind, protocol)
    live_socket = [sock]
    timer = threading.Timer(timeout, lambda: _close_socket(live_socket[0]))
    timer.daemon = True
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        timer.start()
        sock.settimeout(_remaining(deadline))
        sock.connect(address)
        if scheme == "https":
            context = ssl.create_default_context()        # TLS verified for the host, on the address checked for it
            sock = context.wrap_socket(sock, server_hostname=host, do_handshake_on_connect=False)
            live_socket[0] = sock
            sock.settimeout(_remaining(deadline))
            sock.do_handshake()
        connection.sock = sock
        connection.request("GET", target, headers={"Accept": ", ".join(MEDIA_TYPES), "Accept-Encoding": "identity",
                                                   "User-Agent": USER_AGENT})
        response = connection.getresponse()
        _remaining(deadline)
        if response.status in _REDIRECTS:
            location = response.getheader("Location")
            if not location:
                raise ImageFetchError("image redirect has no destination")
            return None, location, None
        if response.status != 200:
            raise ImageFetchError(f"image download returned HTTP {response.status}")
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise ImageFetchError("compressed HTTP image responses are unsupported")
        media = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if media not in MEDIA_TYPES:
            raise ImageFetchError("image URL content type must be JPEG, PNG, WebP or GIF")
        length = response.getheader("Content-Length")
        if length is not None:
            if not length.isascii() or not length.isdecimal() or int(length) > max_bytes:
                raise ImageFetchError(f"image larger than {max_bytes} bytes (GLM53_TF_VISION_MAX_BYTES)")
        data = bytearray()
        while len(data) <= max_bytes:
            try:
                sock.settimeout(_remaining(deadline))
            except OSError:
                # (ours) http.client closed the connection's socket for a ``Connection: close`` / HTTP/1.0 reply; the
                # body still reads through the response's file, bounded by the watchdog and the deadline
                pass
            chunk = response.read1(min(64 * 1024, max_bytes + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > max_bytes:
            raise ImageFetchError(f"image larger than {max_bytes} bytes (GLM53_TF_VISION_MAX_BYTES)")
        _remaining(deadline)
        return bytes(data), None, media
    finally:
        timer.cancel()
        connection.close()
        _close_socket(sock)


def fetch_image(url: str, *, max_bytes: int, deadline: float, policy: Policy = Policy()) -> tuple[bytes, str]:
    """(bytes, declared type) of an image URL: each hop (the URL, then every redirect) checked, resolved, its
    addresses checked, then fetched from the checked address; everything before ``deadline`` (``time.monotonic``)."""

    try:
        for redirect in range(policy.max_redirects + 1):
            scheme, host, port, target = check_url(url, policy)
            addresses = _resolve(host, port, deadline, policy)
            data, location, media = _request(scheme, host, port, target, addresses, max_bytes, deadline)
            if location is None:
                return data, media
            if redirect == policy.max_redirects:
                raise ImageFetchError("image download has too many redirects")
            url = urljoin(url, location)
    except ImageFetchError:
        raise
    except (OSError, ValueError, http.client.HTTPException):
        raise ImageFetchError("image download failed or timed out") from None
    raise ImageFetchError("image download failed")
