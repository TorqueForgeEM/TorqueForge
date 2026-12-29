"""Corrects web/pyodide/pyodide.asm.mjs (called by pack.py; does nothing where it is done already).

Python hands addresses to JavaScript as signed 32-bit numbers. Most of Pyodide's code makes them positive (``>>> 0``); the
places below do not: with more than 2 GB in use, texts and bytes came from the wrong end of the memory and the page
stopped. ``tests/big_memory.mjs`` checks it."""
import sys

FILE = "web/pyodide/pyodide.asm.mjs"
PLACES = [
    ("function _python2js_ascii(ptr,len){try{", "function _python2js_ascii(ptr,len){ptr>>>=0;try{"),
    ("function JsvBuffer_assignToPtr(buf,ptr){try{", "function JsvBuffer_assignToPtr(buf,ptr){ptr>>>=0;try{"),
    ("function JsvBuffer_assignFromPtr(buf,ptr){try{", "function JsvBuffer_assignFromPtr(buf,ptr){ptr>>>=0;try{"),
    ("Module.python2js_buffer_1d_contiguous=function(t,e,r){let n=e*r;",
     "Module.python2js_buffer_1d_contiguous=function(t,e,r){t>>>=0;let n=e*r;"),
    ("var zeroMemory=(ptr,size)=>HEAPU8.fill(0,ptr,ptr+size);",
     "var zeroMemory=(ptr,size)=>{ptr>>>=0;HEAPU8.fill(0,ptr,ptr+size)};"),
]


def patch(path=FILE):
    with open(path, encoding="utf-8", newline="") as f:
        old = text = f.read()
    for a, b in PLACES:
        if text.count(b) == 1 and a not in text:
            continue
        if text.count(a) != 1:
            sys.exit(f"{path}: not the expected Pyodide, look at this place again: {a}")
        text = text.replace(a, b)
    if text != old:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    return text != old


if __name__ == "__main__":
    print("corrected" if patch() else "was corrected already")
