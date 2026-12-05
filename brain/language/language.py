from voice.api.stream import SENTENCE_END


def stream_sentences(token_stream):
    """
    Turn a token stream into sentences, yielding on sentence boundaries.
    """
    buf = ""
    for text in token_stream:
        buf += text
        while True:
            ends = [buf.index(ch) for ch in SENTENCE_END if ch in buf]
            if not ends:
                break
            idx = min(ends)
            # 把连续的句末标点一起吃掉："..." / "！！" 不应拆成多句
            end = idx + 1
            while end < len(buf) and buf[end] in SENTENCE_END:
                end += 1
            yield buf[:end]
            buf = buf[end:]
    # 收尾：若末尾是没标点结束的残句（被截断），丢弃不念，避免念半句。
    tail = buf.strip()
    if tail and tail[-1] in SENTENCE_END:
        yield tail
