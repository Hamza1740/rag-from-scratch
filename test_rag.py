from rag import chunk

def test_chunk_overlap():
    words = [f"w{i}" for i in range(250)]
    parts = chunk(" ".join(words), size=100, overlap=20)
    assert parts[0].split()[-20:] == parts[1].split()[:20]  # overlap carried over
    assert parts[-1].split()[-1] == "w249"                   # nothing dropped at the end
    assert chunk("short text") == ["short text"]
