"""The one tokenizer rule, shared by the Rust index, the Go server and this package:
maximal runs of ASCII letters and digits, lower-cased; every other byte separates."""


def tokenize(text: str) -> list:
    out, current = [], bytearray()
    for byte in text.encode("utf-8"):
        if 48 <= byte <= 57 or 97 <= byte <= 122:
            current.append(byte)
        elif 65 <= byte <= 90:
            current.append(byte + 32)
        elif current:
            out.append(current.decode("ascii"))
            current = bytearray()
    if current:
        out.append(current.decode("ascii"))
    return out
