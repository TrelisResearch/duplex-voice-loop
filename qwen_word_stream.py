"""Incremental text/audio bridge for the pinned Metal Qwen CustomVoice decoder."""

import ctypes
import queue
import threading
from importlib.resources import files

import numpy as np
from qwentts_cpp import QwenTTS
from qwentts_cpp._binding import QT_AUDIO_CHUNK_CB, QT_CANCEL_CB, QtTTSParams

# Return a borrowed UTF-8 string to the inference thread, or signal end of input.
_NEXT_WORD = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
_NO_PCM = np.empty(0, dtype=np.float32)


class QwenWordModel:
    def __init__(self, model_id: str):
        library = files("duplex_qwen_native").joinpath("libduplex_qwen.dylib")
        self.model = QwenTTS.from_pretrained(model_id, quant="Q8_0", library_path=str(library), log_level="warning")
        self.synthesize = self.model.library._lib.qt_synthesize_words
        self.synthesize.argtypes = [ctypes.c_void_p, ctypes.POINTER(QtTTSParams), _NEXT_WORD, ctypes.c_void_p]
        self.synthesize.restype = ctypes.c_int

    def stream_words(self, first, words, stop, speaker):
        # A small queue carries owned PCM from GGML's compute thread to duplex-tts.
        packets = queue.Queue(maxsize=2)
        closed = threading.Event()
        done = object()
        error = []
        markers = [first]
        borrowed_word = None

        def cancelled():
            return closed.is_set() or stop.is_set()

        def put(item):
            while not cancelled():
                try:
                    packets.put(item, timeout=0.02)
                    return True
                except queue.Full:
                    continue
            return False

        @_NEXT_WORD
        def next_word(_):
            nonlocal borrowed_word
            while not cancelled():
                try:
                    word = words.get(timeout=0.02)
                except queue.Empty:
                    continue
                if word is None:
                    break
                markers.append(word)
                borrowed_word = ctypes.create_string_buffer((" " + word).encode(errors="replace"))
                return ctypes.addressof(borrowed_word)
            return None

        @QT_AUDIO_CHUNK_CB
        def on_audio(samples, size, _):
            waveform = np.ctypeslib.as_array(samples, shape=(size,)).copy()
            marker = " ".join(markers) or None
            markers.clear()
            return put((waveform, marker))

        def run():
            try:
                params = QtTTSParams()
                self.model.library._lib.qt_tts_default_params(ctypes.byref(params))
                params.text, params.lang, params.speaker = first.encode(), b"english", speaker.encode()
                params.seed, params.temperature, params.max_new_tokens = 42, 0.65, 2048
                params.cancel = QT_CANCEL_CB(lambda _: cancelled())
                params.on_chunk = on_audio
                with self.model._lock:
                    status = self.synthesize(self.model._require_ctx(), ctypes.byref(params), next_word, None)
                    if status and not cancelled():
                        raise RuntimeError(self.model.library.last_error() or f"Qwen synthesis failed ({status})")
            except Exception as exc:
                error.append(exc)
            finally:
                put(done)

        worker = threading.Thread(target=run, name="qwen-stream")
        worker.start()
        try:
            while not cancelled():
                try:
                    item = packets.get(timeout=0.02)
                except queue.Empty:
                    # Check the playout deadline while the model waits for text.
                    yield _NO_PCM, None
                    continue
                if item is done:
                    if error:
                        raise error[0]
                    break
                yield item
        finally:
            closed.set()
            worker.join()
