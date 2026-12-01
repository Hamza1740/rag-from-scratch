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


from rag import quote_is_verbatim


def test_quote_check():
    ctx = "[1] (source: a.md)\nOverlap repeats the last few words of one chunk."
    assert quote_is_verbatim('Quote: [1] "overlap repeats the last  few words"\nAnswer: x [1]', ctx)
    assert not quote_is_verbatim('Quote: [1] "overlap keeps related text together"\nAnswer: x', ctx)
    assert not quote_is_verbatim("[1]", ctx)  # the bare-citation failure seen with llama3.2:3b
    assert quote_is_verbatim('Quote: [1] "<Overlap repeats the last few words of one chunk.>"', ctx)
    assert quote_is_verbatim('Quote: [1] "It matches "car" here"', '[1] It matches "car" here.')


from rag import answer_text


def test_answer_text_strips_quote_and_warning():
    reply = 'Quote: [1] "x"\nAnswer: it times out [1].\n\n(warning: the quoted evidence was not found)'
    assert answer_text(reply) == "it times out [1]."
    assert answer_text("I don't know.") == "I don't know."


from rag import judge


def test_judge_rule_needs_no_model():
    for reply in ["[1]", "I don't know.", "Answer: [2]."]:
        v = judge("q", "ctx", reply)
        assert v["supported"] is True and v["answers_question"] is False
