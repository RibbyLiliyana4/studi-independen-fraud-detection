"""Stub lokal untuk `ssl` dan `_multiprocessing` saat DLL asli diblokir Windows Application Control (hanya untuk HTTP lokal)."""

import enum
import sys
import types


# --- 1. Stub _multiprocessing ---
def _install_multiprocessing_stub() -> None:
    if "_multiprocessing" in sys.modules:
        return

    mod = types.ModuleType("_multiprocessing")

    class SemLock:
        SEM_VALUE_MAX = 2147483647

        def __init__(self, kind=0, value=0, maxvalue=0, name=None, unlink=False):
            self.kind = kind
            self.handle = 0
            self.name = name or "/__stub_sem__"
            self.maxvalue = maxvalue
            self._value = value

        def acquire(self, block=True, timeout=None):
            return True

        def release(self):
            pass

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *args):
            self.release()

        def _count(self):
            return 0

        def _is_mine(self):
            return True

        def _is_zero(self):
            return self._value == 0

        def _get_value(self):
            return self._value

        @staticmethod
        def _rebuild(*args):
            return SemLock()

    mod.SemLock = SemLock

    def sem_unlink(name):
        pass

    mod.sem_unlink = sem_unlink

    # Windows-specific stubs (closesocket, recv, send, address_of_buffer)
    def closesocket(handle):
        pass

    def recv(handle, size):
        return b""

    def send(handle, buf):
        return len(buf) if buf else 0

    def address_of_buffer(buf):
        return 0

    mod.closesocket = closesocket
    mod.recv = recv
    mod.send = send
    mod.address_of_buffer = address_of_buffer

    sys.modules["_multiprocessing"] = mod


# --- 2. Stub ssl ---
def _install_ssl_stub() -> None:
    if "ssl" in sys.modules:
        try:
            sys.modules["ssl"].SSLContext
            return
        except AttributeError:
            pass

    mod = types.ModuleType("ssl")

    # -- Enums & Constants --
    class VerifyMode(enum.IntEnum):
        CERT_NONE = 0
        CERT_OPTIONAL = 1
        CERT_REQUIRED = 2

    class Options(enum.IntFlag):
        OP_ALL = 0x80000BFF
        OP_NO_SSLv2 = 0x01000000
        OP_NO_SSLv3 = 0x02000000
        OP_NO_TLSv1 = 0x04000000
        OP_NO_TLSv1_1 = 0x10000000
        OP_NO_COMPRESSION = 0x00020000

    class _SSLMethod(enum.IntEnum):
        PROTOCOL_SSLv23 = 2
        PROTOCOL_TLS = 2
        PROTOCOL_TLS_CLIENT = 16
        PROTOCOL_TLS_SERVER = 17
        PROTOCOL_TLSv1_2 = 5

    mod.VerifyMode = VerifyMode
    mod.CERT_NONE = VerifyMode.CERT_NONE
    mod.CERT_OPTIONAL = VerifyMode.CERT_OPTIONAL
    mod.CERT_REQUIRED = VerifyMode.CERT_REQUIRED

    mod.Options = Options
    mod.OP_ALL = Options.OP_ALL
    mod.OP_NO_SSLv2 = Options.OP_NO_SSLv2
    mod.OP_NO_SSLv3 = Options.OP_NO_SSLv3
    mod.OP_NO_TLSv1 = Options.OP_NO_TLSv1
    mod.OP_NO_TLSv1_1 = Options.OP_NO_TLSv1_1
    mod.OP_NO_COMPRESSION = Options.OP_NO_COMPRESSION

    mod.PROTOCOL_SSLv23 = _SSLMethod.PROTOCOL_SSLv23
    mod.PROTOCOL_TLS = _SSLMethod.PROTOCOL_TLS
    mod.PROTOCOL_TLS_CLIENT = _SSLMethod.PROTOCOL_TLS_CLIENT
    mod.PROTOCOL_TLS_SERVER = _SSLMethod.PROTOCOL_TLS_SERVER
    mod.PROTOCOL_TLSv1_2 = _SSLMethod.PROTOCOL_TLSv1_2

    mod.HAS_SNI = True
    mod.HAS_ALPN = True
    mod.HAS_ECDH = True
    mod.HAS_NPN = False
    mod.HAS_TLSv1_3 = False
    mod.OPENSSL_VERSION = "OpenSSL 3.0.0-stub"
    mod.OPENSSL_VERSION_INFO = (3, 0, 0, 0, 0)

    # -- Exception classes --
    class SSLError(OSError):
        pass

    class SSLZeroReturnError(SSLError):
        pass

    class SSLWantReadError(SSLError):
        pass

    class SSLWantWriteError(SSLError):
        pass

    class SSLSyscallError(SSLError):
        pass

    class SSLEOFError(SSLError):
        pass

    class CertificateError(ValueError):
        pass

    mod.SSLError = SSLError
    mod.SSLZeroReturnError = SSLZeroReturnError
    mod.SSLWantReadError = SSLWantReadError
    mod.SSLWantWriteError = SSLWantWriteError
    mod.SSLSyscallError = SSLSyscallError
    mod.SSLEOFError = SSLEOFError
    mod.CertificateError = CertificateError

    # -- Minimal classes --
    class SSLSocket:
        pass

    class MemoryBIO:
        pass

    class SSLObject:
        pass

    class SSLContext:
        def __init__(self, protocol=_SSLMethod.PROTOCOL_TLS):
            self.protocol = protocol
            self.verify_mode = VerifyMode.CERT_NONE
            self.check_hostname = False
            self.options = Options.OP_ALL
            self.minimum_version = 0
            self.maximum_version = 0

        def load_cert_chain(self, *a, **kw):
            pass

        def load_verify_locations(self, *a, **kw):
            pass

        def load_default_certs(self, *a, **kw):
            pass

        def set_default_verify_paths(self):
            pass

        def set_ciphers(self, *a, **kw):
            pass

        def set_alpn_protocols(self, *a, **kw):
            pass

        def wrap_socket(self, sock, *a, **kw):
            return sock

        def wrap_bio(self, *a, **kw):
            return SSLObject()

    mod.SSLSocket = SSLSocket
    mod.MemoryBIO = MemoryBIO
    mod.SSLObject = SSLObject
    mod.SSLContext = SSLContext

    def create_default_context(*a, **kw):
        return SSLContext()

    def _create_unverified_context(*a, **kw):
        return SSLContext()

    class DefaultVerifyPaths:
        cafile = None
        capath = None
        openssl_cafile_env = "SSL_CERT_FILE"
        openssl_cafile = ""
        openssl_capath_env = "SSL_CERT_DIR"
        openssl_capath = ""

    def get_default_verify_paths():
        return DefaultVerifyPaths()

    mod.create_default_context = create_default_context
    mod._create_default_context = create_default_context
    mod._create_unverified_context = _create_unverified_context
    mod._create_stdlib_context = _create_unverified_context
    mod.DefaultVerifyPaths = DefaultVerifyPaths
    mod.get_default_verify_paths = get_default_verify_paths

    # Also stub the internal _ssl module
    _ssl_mod = types.ModuleType("_ssl")
    _ssl_mod.OPENSSL_VERSION = mod.OPENSSL_VERSION
    _ssl_mod.OPENSSL_VERSION_INFO = mod.OPENSSL_VERSION_INFO
    _ssl_mod.CERT_NONE = 0
    _ssl_mod.CERT_OPTIONAL = 1
    _ssl_mod.CERT_REQUIRED = 2
    _ssl_mod.PROTOCOL_TLS = 2
    _ssl_mod.PROTOCOL_TLS_CLIENT = 16
    _ssl_mod.PROTOCOL_TLS_SERVER = 17
    _ssl_mod.HAS_SNI = True
    sys.modules["_ssl"] = _ssl_mod

    sys.modules["ssl"] = mod


# Pasang semua stub saat modul diimpor
_install_multiprocessing_stub()
_install_ssl_stub()
