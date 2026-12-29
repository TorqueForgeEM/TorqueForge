"""A large result of the solver, unpacked while its pieces are let go: whole, it would be in memory three times."""
import pickle


class Pieces:
    """Bytes in pieces as a file to read once."""

    def __init__(self, parts):
        self._parts, self._at = [memoryview(p) for p in reversed(parts)], 0
        parts.clear()

    def readinto(self, into):
        into, n = memoryview(into).cast("B"), 0
        while n < len(into) and self._parts:
            p = self._parts[-1]
            k = min(len(into) - n, len(p) - self._at)
            into[n:n + k] = p[self._at:self._at + k]
            n, self._at = n + k, self._at + k
            if self._at == len(p):
                self._parts.pop()
                self._at = 0
        return n

    def read(self, n=-1):
        if n is None or n < 0:
            n = sum(len(p) for p in self._parts) - self._at
        out = bytearray(min(n, sum(len(p) for p in self._parts) - self._at))
        self.readinto(out)
        return bytes(out)

    def readline(self):
        out = []
        while not out or out[-1] != b"\n":
            c = self.read(1)
            if not c:
                break
            out.append(c)
        return b"".join(out)


def unpack(parts):
    """The object pickled in ``parts`` (a list of bytes, empty afterwards)."""
    return pickle.load(Pieces(parts))
