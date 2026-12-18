"""
voicekit - Python SDK for the Voicekit voice-agent server.
"""

from .client import VoicekitClient
from .exceptions import (
    HandshakeError,
    NotConnectedError,
    PolicyError,
    ProtocolError,
    VoicekitError,
)
from .protocol import SessionConfigFrame

# Public alias - SessionConfig is the name consumers import
SessionConfig = SessionConfigFrame

__all__ = [
    "HandshakeError",
    "NotConnectedError",
    "PolicyError",
    "ProtocolError",
    "SessionConfig",
    "SessionConfigFrame",
    "VoicekitClient",
    "VoicekitError",
]
