"""Wire protocol between browser/bench client and server (one WebSocket).

Binary frames carry media and start with a 1-byte kind:
  client -> server
    0x01 AUDIO_IN  : int16 little-endian PCM, 16 kHz mono (512 samples = 32 ms)
    0x02 VIDEO_IN  : one JPEG-encoded camera frame
  server -> client
    0x10 AUDIO_OUT : header <B I I> (kind, turn_id, seq) + int16 PCM, mono, TTS rate

Text frames carry JSON control messages: {"type": ..., ...}.
"""
import struct

AUDIO_IN = 0x01
VIDEO_IN = 0x02
AUDIO_OUT = 0x10

IN_SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms @ 16 kHz, the window Silero VAD expects
FRAME_MS = FRAME_SAMPLES * 1000 // IN_SAMPLE_RATE  # 32

_AUDIO_OUT_HDR = struct.Struct("<BII")


def pack_audio_out(turn_id: int, seq: int, pcm: bytes) -> bytes:
    return _AUDIO_OUT_HDR.pack(AUDIO_OUT, turn_id, seq) + pcm


def unpack_audio_out(data: bytes) -> tuple[int, int, bytes]:
    _, turn_id, seq = _AUDIO_OUT_HDR.unpack_from(data)
    return turn_id, seq, data[_AUDIO_OUT_HDR.size:]
