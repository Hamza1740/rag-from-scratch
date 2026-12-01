from rag import chunk

def test_chunk_overlap():
    words = [f"w{i}" for i in range(250)]
    parts = chunk(" ".join(words), size=100, overlap=20)
    assert parts[0].split()[-20:] == parts[1].split()[:20]  # overlap carried over
    assert parts[-1].split()[-1] == "w249"                   # nothing dropped at the end
    assert chunk("short text") == ["short text"]


from rag import bm25, rrf, tokenize


def test_tokenize_keeps_codes_drops_stopwords():
    assert tokenize("What does ERR_4012 mean?") == ["err_4012"]


def test_bm25_rare_exact_term_wins():
    chunks = ["ERR_4012 sync timed out", "ERR_4013 login timed out", "chunking overlap words"]
    scores = bm25("ERR_4012", chunks)
    assert scores[0] > 0 and scores[1] == 0 and scores[2] == 0


def test_rrf_prefers_agreement():
    # chunk 1 is 2nd in dense but 1st in keyword, so it beats dense-only favourite 0
    assert rrf([[0, 1, 2], [1]])[0] == 1
