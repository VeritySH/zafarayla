#!/usr/bin/env python3
# Copyright (C) 2026 VeritySH. Zafarayla - NieR:Automata reflex agent.
# SPDX-License-Identifier: AGPL-3.0-only
# Additional terms under AGPL v3 s.7: preserve this attribution and the NOTICE
# file in all copies and derivatives; mark modified versions clearly.

"""VkcaptureFeed - standalone latest-frame feed for the agent.

Forked from vkcapture-consumer (ngesa-cloud). Exposes latest() -> np.ndarray
(BGRA, HxWx4) via an in-place-updated dmabuf mapped from the obs-vkcapture
Vulkan layer. No clip logic, no analyzer queue.
"""
import fcntl
import mmap
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

SOCK_PATH = b"/com/obsproject/vkcapture"
CAPTURE_CLIENT_DATA_TYPE = 10
CAPTURE_TEXTURE_DATA_TYPE = 11
CAPTURE_CONTROL_DATA_SIZE = 32
CAPTURE_CLIENT_DATA_SIZE = 128
CAPTURE_TEXTURE_DATA_SIZE = 128

DMA_BUF_IOCTL_SYNC = 0x40086200
DMA_BUF_SYNC_READ = 0x01
DMA_BUF_SYNC_START = 0x00
DMA_BUF_SYNC_END = 0x04

DRM_FORMAT_ARGB8888 = 0x34325241
DRM_FORMAT_XRGB8888 = 0x34325258
DRM_FORMAT_ABGR8888 = 0x34324241
DRM_FORMAT_XBGR8888 = 0x34324258

FORMAT_TO_PIXFMT = {
    DRM_FORMAT_ARGB8888: "bgra",
    DRM_FORMAT_XRGB8888: "bgr0",
    DRM_FORMAT_ABGR8888: "rgba",
    DRM_FORMAT_XBGR8888: "rgb0",
}

CLIENT_DATA_FMT = "<B48s79s"
TEXTURE_DATA_FMT = "<BB" + "i" * 11 + "QIBI65s"
CONTROL_DATA_FMT = "<BBBB16s12s"


@dataclass
class TextureState:
    width: int = 0
    height: int = 0
    format: int = 0
    strides: tuple = (0, 0, 0, 0)
    offsets: tuple = (0, 0, 0, 0)
    modifier: int = 0
    winid: int = 0
    flip: bool = False
    color_space: int = 0
    buf_fds: list = field(default_factory=list)
    mm: Optional[mmap.mmap] = None
    map_size: int = 0

    def teardown(self):
        if self.mm is not None:
            try:
                self.mm.close()
            except (BufferError, ValueError):
                pass
            self.mm = None
        for fd in self.buf_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self.buf_fds = []
        self.map_size = 0


def parse_client_data(buf):
    msg_type, exe, _ = struct.unpack(CLIENT_DATA_FMT, buf)
    return msg_type, exe.split(b"\x00", 1)[0].decode(errors="replace")


def parse_texture_data(buf):
    (msg_type, nfd, w, h, fmt, s0, s1, s2, s3, o0, o1, o2, o3,
     modifier, winid, flip, color_space, _pad) = struct.unpack(TEXTURE_DATA_FMT, buf)
    return TextureState(
        width=w, height=h, format=fmt,
        strides=(s0, s1, s2, s3), offsets=(o0, o1, o2, o3),
        modifier=modifier, winid=winid, flip=bool(flip), color_space=color_space,
    ), nfd


def build_control(capturing=True, no_modifiers=False, linear=False,
                  map_host=False, device_uuid=b"\x00" * 16):
    return struct.pack(
        CONTROL_DATA_FMT,
        1 if capturing else 0,
        1 if no_modifiers else 0,
        1 if linear else 0,
        1 if map_host else 0,
        device_uuid[:16],
        b"\x00" * 12,
    )


def recv_msg_with_fds(sock, maxfds=4):
    msg, ancdata, _flags, _addr = sock.recvmsg(
        CAPTURE_TEXTURE_DATA_SIZE, socket.CMSG_SPACE(4 * maxfds),
    )
    fds = []
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            n = len(cmsg_data) // 4
            for i in range(n):
                fds.append(struct.unpack("i", cmsg_data[i * 4:(i + 1) * 4])[0])
    return msg, fds


def dma_buf_sync(fd, start, read):
    flags = (DMA_BUF_SYNC_START if start else DMA_BUF_SYNC_END)
    if read:
        flags |= DMA_BUF_SYNC_READ
    buf = bytearray(8)
    struct.pack_into("<Q", buf, 0, flags)
    fcntl.ioctl(fd, DMA_BUF_IOCTL_SYNC, buf)


def map_dmabuf(fd):
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        size = os.lseek(fd, 0, os.SEEK_END)
        if size <= 0:
            return None, 0
        mm = mmap.mmap(fd, size, prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
        return mm, size
    except OSError:
        return None, 0


def read_frame(tex):
    if tex.mm is None or not tex.buf_fds:
        return None
    if tex.width <= 0 or tex.height <= 0:
        return None
    if tex.format not in FORMAT_TO_PIXFMT:
        return None
    stride = tex.strides[0] if tex.strides[0] else tex.width * 4
    offset = tex.offsets[0] if tex.offsets[0] > 0 else 0
    needed = stride * tex.height
    if offset + needed > tex.map_size:
        return None
    fd0 = tex.buf_fds[0]
    try:
        dma_buf_sync(fd0, start=True, read=True)
        try:
            raw = np.frombuffer(tex.mm, dtype=np.uint8, count=needed, offset=offset)
            frame = raw.reshape((tex.height, stride // 4, 4))[:, :tex.width, :]
            if tex.flip:
                frame = frame[::-1, :, :]
            return np.ascontiguousarray(frame)
        finally:
            dma_buf_sync(fd0, start=False, read=True)
    except (OSError, ValueError, IndexError):
        return None


class VkcaptureFeed:
    def __init__(self, poll_hz=120.0, exe_filter=None, verbose=True):
        self.poll_hz = poll_hz
        self.exe_filter = exe_filter
        self.verbose = verbose
        self.tex = None
        self._latest = None
        self._latest_lock = threading.Lock()
        self._running = False
        self._listen_sock = None
        self._client_conn = None

    def _log(self, *a):
        if self.verbose:
            print("[feed]", *a, flush=True)

    def start(self):
        self._running = True
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(b"\x00" + SOCK_PATH)
        s.listen(4)
        s.settimeout(0.5)
        self._listen_sock = s
        self._log("listening on", SOCK_PATH.decode())
        threading.Thread(target=self._accept_loop, daemon=True).start()
        return self

    def _accept_loop(self):
        while self._running:
            try:
                conn, _ = self._listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._log("client connected")
            self._client_conn = conn
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn):
        conn.settimeout(1.0)
        tex = None
        deadline = time.monotonic() + 30.0
        while self._running and tex is None:
            if time.monotonic() > deadline:
                self._log("handshake timeout")
                conn.close()
                return
            try:
                msg, fds = recv_msg_with_fds(conn)
            except socket.timeout:
                continue
            except OSError:
                self._log("conn error in handshake")
                conn.close()
                return
            if not msg:
                conn.close()
                return
            mt = msg[0]
            if mt == CAPTURE_CLIENT_DATA_TYPE and len(msg) == CAPTURE_CLIENT_DATA_SIZE:
                _t, exe = parse_client_data(msg)
                self._log("client exe:", exe)
                if self.exe_filter and self.exe_filter not in exe:
                    self._log("filter reject:", exe)
                    conn.close()
                    return
                conn.sendall(build_control(capturing=True, map_host=True, linear=True))
            elif mt == CAPTURE_TEXTURE_DATA_TYPE and len(msg) == CAPTURE_TEXTURE_DATA_SIZE:
                t, nfd = parse_texture_data(msg)
                if len(fds) != nfd or nfd <= 0:
                    self._log("fd mismatch header=", nfd, "got=", len(fds))
                    for fd in fds:
                        try: os.close(fd)
                        except OSError: pass
                    continue
                if nfd != 1:
                    self._log("multi-plane nfd=", nfd)
                    for fd in fds:
                        try: os.close(fd)
                        except OSError: pass
                    continue
                mm, size = map_dmabuf(fds[0])
                if mm is None:
                    self._log("mmap failed")
                    for fd in fds:
                        try: os.close(fd)
                        except OSError: pass
                    continue
                t.buf_fds = fds
                t.mm = mm
                t.map_size = size
                tex = t
                self.tex = t
                self._log("texture %dx%d fmt=0x%x stride=%d" % (t.width, t.height, t.format, t.strides[0]))

        if tex is None:
            conn.close()
            return

        conn.setblocking(False)
        frame_dt = 1.0 / self.poll_hz
        next_tick = time.monotonic()
        while self._running:
            while True:
                try:
                    msg, fds = recv_msg_with_fds(conn)
                except BlockingIOError:
                    break
                except OSError:
                    self._log("conn closed")
                    conn.close()
                    return
                if not msg:
                    self._log("conn EOF")
                    conn.close()
                    return
                if msg[0] == CAPTURE_TEXTURE_DATA_TYPE and len(msg) == CAPTURE_TEXTURE_DATA_SIZE:
                    t, nfd = parse_texture_data(msg)
                    if len(fds) != nfd or nfd != 1:
                        for fd in fds:
                            try: os.close(fd)
                            except OSError: pass
                        continue
                    mm, size = map_dmabuf(fds[0])
                    if mm is None:
                        for fd in fds:
                            try: os.close(fd)
                            except OSError: pass
                        continue
                    t.buf_fds = fds
                    t.mm = mm
                    t.map_size = size
                    old = self.tex
                    self.tex = t
                    tex = t
                    if old is not None:
                        old.teardown()
                    self._log("reinit %dx%d" % (t.width, t.height))
            now = time.monotonic()
            if now >= next_tick:
                next_tick = now + frame_dt
                cur = self.tex
                frame = read_frame(cur) if cur is not None else None
                if frame is not None:
                    with self._latest_lock:
                        self._latest = frame
            else:
                time.sleep(min(frame_dt / 4, next_tick - now))

    def latest(self):
        with self._latest_lock:
            return self._latest

    def close(self):
        self._running = False
        if self._client_conn is not None:
            try: self._client_conn.close()
            except OSError: pass
        if self._listen_sock is not None:
            try: self._listen_sock.close()
            except OSError: pass
        if self.tex is not None:
            self.tex.teardown()
            self.tex = None
