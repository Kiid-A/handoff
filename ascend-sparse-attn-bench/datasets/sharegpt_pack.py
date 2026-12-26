"""重新读取固定分片的开头，输出 32K pack 的文档边界。"""
import codecs
import json
import urllib.request

import tiktoken

REV = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
URL = ("https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/"
       f"resolve/{REV}/ShareGPT_V3_unfiltered_cleaned_split.json")

def sample():
    request = urllib.request.Request(URL, headers={"Range": "bytes=0-2097151"})
    with urllib.request.urlopen(request, timeout=40) as stream:
        text = codecs.getincrementaldecoder("utf-8")().decode(stream.read(2097152))
    text = text.lstrip()
    if not text.startswith("["):
        raise ValueError("预期 JSON 数组")
    pos = 1
    decoder = json.JSONDecoder()
    tokenizer = tiktoken.get_encoding("cl100k_base")
    offsets = [0]
    while offsets[-1] < 32768:
        while text[pos] in " \n\r\t,":
            pos += 1
        item, pos = decoder.raw_decode(text, pos)
        turns = "\n".join(turn["value"] for turn in item["conversations"])
        length = len(tokenizer.encode_ordinary(turns))
        if length:
            offsets.append(min(32768, offsets[-1] + length))
    return offsets, length

if __name__ == "__main__":
    offsets, length = sample()
    print(json.dumps({"cu_seqlens": offsets, "last_source_length": length}))
