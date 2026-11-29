from bpe import BPETokenizer, merge

TEXT = "the cat sat on the mat. the cat ate the rat. " * 20


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_round_trip_including_unseen_and_unicode_text():
    tok = BPETokenizer().train(TEXT, vocab_size=300)
    for s in [TEXT, "a completely new sentence", "naive cafe -> naïve café 你好"]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress_common_text():
    tok = BPETokenizer().train(TEXT, vocab_size=300)
    assert len(tok.encode(TEXT)) < len(TEXT.encode()) / 3
    assert " the" in tok.tokens(" the cat")


def test_save_and_load(tmp_path):
    tok = BPETokenizer().train(TEXT, vocab_size=280)
    tok.save(tmp_path / "t.json")
    again = BPETokenizer.load(tmp_path / "t.json")
    assert again.encode(TEXT) == tok.encode(TEXT)
