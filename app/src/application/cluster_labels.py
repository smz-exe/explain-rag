"""Contrastive labels for Research Atlas clusters.

A cluster is named by the terms that set it apart from the other clusters,
weighted with class-based TF-IDF (the scheme BERTopic popularised): a term
scores high when it is frequent inside the cluster and rare across the whole
corpus. Words every cluster shares ("language", "models") cancel out, which
counting words in titles alone could not do.
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from os.path import commonprefix
from typing import NamedTuple

FALLBACK_LABEL = "Research Papers"
SEPARATOR = " · "

MAX_TERMS = 3
# A title states the topic; an abstract also spends words on setup and results.
TITLE_WEIGHT = 2
ABSTRACT_WEIGHT = 1
# A phrase ("human feedback") says more than either of its words, but occurs
# less often than each of them, so it needs a lift to compete.
BIGRAM_BOOST = 1.5
# A phrase replaces one of its own words when it scores at least this share
# of that word and more than one paper uses it.
PHRASE_SHARE = 0.7
MIN_TOKEN_LENGTH = 3
# In clusters this size or larger a term must occur in two papers, so one
# abstract repeating a word cannot name the whole cluster.
SUPPORT_FILTER_MIN_PAPERS = 3
MIN_SUPPORTING_PAPERS = 2
# Two words are one term for labelling when they share a prefix this long that
# covers this share of the shorter word (interpretable / interpretability).
NEAR_DUPLICATE_PREFIX = 6
NEAR_DUPLICATE_SHARE = 0.75

_PHRASE_BREAK = re.compile(r"[^A-Za-z0-9\s-]+")
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_WORD_PARTS = re.compile(r"[\s-]+")


def _words(block: str) -> list[str]:
    """Split a block of whitespace-separated words; long word lists read better so."""
    return block.split()


_ENGLISH_STOPWORDS = _words(
    """
a about above after again against all also although am among an and any are as
at be because been before being below between both but by can could did do does
doing down during each either etc few for from further had has have having he
her here hers him his how however i if in into is it its itself just less may
me might more most much must my neither no nor not of off often on once only or
other our ours out over own per rather same she should since so some such than
that the their theirs them then there these they this those through thus to too
under until up upon us very via was we were what when where whether which while
who whom whose why will with within without would yet you your
"""
)

# Words that describe almost any paper in this corpus, and so name no cluster.
_CORPUS_STOPWORDS = _words(
    """
paper papers work works study studies propose proposed proposes present
presents introduce introduces introduced show shows shown demonstrate
demonstrates find finds found method methods approach approaches technique
techniques result results experiment experiments performance improve improves
improved improvement improvements achieve achieves achieved outperform
outperforms significantly significant existing previous prior recent new novel
state art model models modeling language languages large llm llms neural network
networks learning learn learns trained training train data dataset datasets task
tasks use uses used using based well different various several many first second
one two three across without toward towards make makes making problem problems
small simple better high step steps
"""
)


@dataclass(frozen=True)
class PaperText:
    """The text of one paper that labelling reads."""

    title: str
    abstract: str


@dataclass(frozen=True)
class _ClusterTerms:
    paper_count: int
    weights: Counter[str]
    support: Counter[str]
    surfaces: Mapping[str, Counter[str]]


def _word_key(word: str) -> str:
    """Lower-case a word and drop a plural 's', so counts merge across forms."""
    key = word.lower()
    if len(key) > 4 and key.endswith("s") and not key.endswith(("ss", "us", "is")):
        return key[:-1]
    return key


_STOPWORD_KEYS = frozenset(_word_key(w) for w in _ENGLISH_STOPWORDS + _CORPUS_STOPWORDS)


def _fold_case(token: str) -> str:
    """Lower-case Title-case parts, which owe their capital to position.

    A title capitalises every word and a sentence its first, so "Attention"
    says nothing about how the word is written. All-caps and mixed case
    ("BERT", "LoRA") are how a name is spelled and are kept.
    """
    return "-".join(
        part.lower() if part[:1].isupper() and part[1:].islower() else part
        for part in token.split("-")
    )


def _is_content_word(token: str, key: str) -> bool:
    return (
        len(token) >= MIN_TOKEN_LENGTH
        and any(c.isalpha() for c in token)
        and key not in _STOPWORD_KEYS
    )


def _terms(text: str) -> Iterator[tuple[str, str]]:
    """Yield (key, surface form) for each content word and adjacent word pair.

    Stopwords and punctuation end a phrase, so a pair never spans "of" or a
    sentence boundary.
    """
    for segment in _PHRASE_BREAK.split(text):
        previous: tuple[str, str] | None = None
        for token in _TOKEN.findall(segment):
            key = _word_key(token)
            if not _is_content_word(token, key):
                previous = None
                continue
            current = (key, _fold_case(token))
            yield current
            if previous is not None and previous[0] != key:
                yield f"{previous[0]} {key}", f"{previous[1]} {current[1]}"
            previous = current


def _count(papers: Sequence[PaperText]) -> _ClusterTerms:
    weights: Counter[str] = Counter()
    support: Counter[str] = Counter()
    surfaces: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for paper in papers:
        seen: set[str] = set()
        for weight, text in ((TITLE_WEIGHT, paper.title), (ABSTRACT_WEIGHT, paper.abstract)):
            for key, surface in _terms(text):
                weights[key] += weight
                surfaces[key][surface] += 1
                seen.add(key)
        support.update(seen)
    return _ClusterTerms(len(papers), weights, support, surfaces)


class _Candidate(NamedTuple):
    score: float
    key: str
    papers: int


def _ranked(
    cluster: _ClusterTerms, corpus_counts: Counter[str], mean_class_size: float
) -> list[_Candidate]:
    """Score every eligible term in a cluster, best first, ties by term."""
    size = sum(cluster.weights.values())
    needs_support = cluster.paper_count >= SUPPORT_FILTER_MIN_PAPERS
    scored = []
    for key, count in cluster.weights.items():
        papers = cluster.support[key]
        if needs_support and papers < MIN_SUPPORTING_PAPERS:
            continue
        score = count / size * math.log(1 + mean_class_size / corpus_counts[key])
        if " " in key:
            score *= BIGRAM_BOOST
        scored.append(_Candidate(score, key, papers))
    return sorted(scored, key=lambda c: (-c.score, c.key))


def _near_duplicate(a: str, b: str) -> bool:
    if a == b:
        return True
    shared = len(commonprefix([a, b]))
    return shared >= NEAR_DUPLICATE_PREFIX and shared >= NEAR_DUPLICATE_SHARE * min(len(a), len(b))


def _word_forms(term: str) -> set[str]:
    """Each word of a term, each part of a hyphenated word, and each word unhyphenated."""
    words = term.split()
    return {*_WORD_PARTS.split(term), *(w.replace("-", "") for w in words)}


def _overlaps(a: str, b: str) -> bool:
    """Whether two terms share a word, however it is hyphenated."""
    return any(_near_duplicate(x, y) for x in _word_forms(a) for y in _word_forms(b))


def _phrase_and_word(a: _Candidate, b: _Candidate) -> tuple[_Candidate, _Candidate] | None:
    """Return (phrase, word) when one term is a two-word phrase containing the other."""
    for phrase, word in ((a, b), (b, a)):
        if " " in phrase.key and " " not in word.key and word.key in phrase.key.split():
            return phrase, word
    return None


def _prefers_phrase(phrase: _Candidate, word: _Candidate) -> bool:
    """A phrase stands in for its word when it scores close and is not one paper's."""
    return phrase.score >= PHRASE_SHARE * word.score and phrase.papers >= min(
        MIN_SUPPORTING_PAPERS, word.papers
    )


def _resolve_clash(
    chosen: list[_Candidate], candidate: _Candidate, clashes: list[int]
) -> list[_Candidate]:
    """Settle a candidate that overlaps terms already taken.

    A phrase replaces its own words when it scores nearly as well as each and
    is not one paper's wording, so "Human feedback" replaces "Human" and
    "Feedback". A word replaces a phrase it belongs to otherwise. Any other
    overlap is a near-duplicate, and the term taken first stays.
    """
    pairs = [_phrase_and_word(candidate, chosen[i]) for i in clashes]
    if any(pair is None for pair in pairs):
        return chosen
    known = [pair for pair in pairs if pair is not None]
    if all(phrase is candidate for phrase, _ in known):
        if not all(_prefers_phrase(candidate, word) for _, word in known):
            return chosen
        first, rest = clashes[0], set(clashes[1:])
        return [candidate if i == first else c for i, c in enumerate(chosen) if i not in rest]
    phrase, word = known[0]
    if len(known) == 1 and not _prefers_phrase(phrase, word):
        return [word if i == clashes[0] else c for i, c in enumerate(chosen)]
    return chosen


def _pick(ranked: list[_Candidate]) -> list[str]:
    """Take the top terms, settling overlaps with terms already taken."""
    chosen: list[_Candidate] = []
    for candidate in ranked:
        clashes = [i for i, taken in enumerate(chosen) if _overlaps(candidate.key, taken.key)]
        if clashes:
            chosen = _resolve_clash(chosen, candidate, clashes)
        elif len(chosen) < MAX_TERMS:
            chosen = [*chosen, candidate]
    return [c.key for c in chosen]


def _display(surfaces: Counter[str]) -> str:
    """Show a term the way the papers most often write it, first letter capitalised."""
    surface = min(surfaces.items(), key=lambda item: (-item[1], item[0]))[0]
    return surface[:1].upper() + surface[1:]


def _label(cluster: _ClusterTerms, ranked: list[_Candidate]) -> str:
    keys = _pick(ranked)
    if not keys:
        return FALLBACK_LABEL
    return SEPARATOR.join(_display(cluster.surfaces[key]) for key in keys)


def _owners(ranked: Mapping[int, list[_Candidate]]) -> dict[str, int]:
    """Give each term to the cluster where it scores highest, ties to the lower ID.

    A term then names one cluster only, so two clusters about attention are
    told apart by what else they are about rather than both called "Attention".
    """
    best: dict[str, tuple[float, int]] = {}
    for cid in sorted(ranked):
        for candidate in ranked[cid]:
            if candidate.key not in best or candidate.score > best[candidate.key][0]:
                best[candidate.key] = (candidate.score, cid)
    return {key: cid for key, (_, cid) in best.items()}


def label_clusters(
    clusters: Mapping[int, Sequence[PaperText]],
    background: Sequence[PaperText] = (),
) -> dict[int, str]:
    """Name each cluster by the terms that distinguish it from the rest.

    Args:
        clusters: The papers in each cluster, keyed by cluster ID.
        background: Papers in no cluster. They count toward how common a term
            is across the corpus, which sharpens the contrast, but get no label.

    Returns:
        A label for every cluster ID, at most three terms joined by " · ",
        or FALLBACK_LABEL when a cluster has no usable words.
    """
    counted = {cluster_id: _count(papers) for cluster_id, papers in clusters.items()}
    classes = [*counted.values(), *([_count(background)] if background else [])]
    corpus_counts: Counter[str] = Counter()
    for terms in classes:
        corpus_counts.update(terms.weights)
    if not corpus_counts:
        return dict.fromkeys(clusters, FALLBACK_LABEL)

    mean_class_size = sum(corpus_counts.values()) / len(classes)
    ranked = {cid: _ranked(terms, corpus_counts, mean_class_size) for cid, terms in counted.items()}
    owners = _owners(ranked)
    return {
        cid: _label(counted[cid], [c for c in candidates if owners[c.key] == cid] or candidates)
        for cid, candidates in ranked.items()
    }
