import nltk
from nltk import RegexpParser, pos_tag, word_tokenize

def _ensure_nltk_data():
    resources = [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

def get_chunks(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty.")
    _ensure_nltk_data()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    grammar = r"""
        NP: {<DT>?<JJ.*>*<NN.*>+}
        VP: {<MD>?<VB.*><RB.*>*<VB.*>*}
        PP: {<IN><NP>}
        ADJP: {<RB.*>?<JJ.*>+}
    """
    return RegexpParser(grammar).parse(tagged).pformat(margin=100)
