import os
import tempfile


class CameraInUseError(RuntimeError):
    pass


class CameraLock:
    def __init__(self):
        self._file = None

    def acquire(self):
        lock_path = os.path.join(tempfile.gettempdir(), "hygieneguard-webcam.lock")
        self._file = open(lock_path, "a+b")
        self._file.seek(0, os.SEEK_END)
        if self._file.tell() == 0:
            self._file.write(b"\0")
            self._file.flush()
        self._file.seek(0)

        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self._file.close()
            self._file = None
            raise CameraInUseError(
                "The webcam is already owned by another HygieneGuard detector."
            ) from error

    def release(self):
        if self._file is None:
            return

        self._file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        self._file.close()
        self._file = None
