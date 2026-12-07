"""Tests for contrastive cluster labels (class-based TF-IDF)."""

from src.application.cluster_labels import FALLBACK_LABEL, PaperText, label_clusters

# Every cluster below talks about language models, so a label that leads with
# "language" or "models" has not contrasted the clusters at all.
RETRIEVAL = [
    PaperText(
        "Retrieval-Augmented Generation for Knowledge-Intensive Tasks",
        "Large language models store knowledge in their parameters. We combine a "
        "retriever with a generator so the model can retrieve passages.",
    ),
    PaperText(
        "Dense Passage Retrieval for Open-Domain Question Answering",
        "Retrieval of passages with dense vectors outperforms sparse retrieval "
        "for language models answering questions.",
    ),
    PaperText(
        "Improving Language Models by Retrieving from Trillions of Tokens",
        "We enhance language models with retrieval over a large corpus of "
        "passages, conditioning generation on retrieved chunks.",
    ),
]

QUANTIZATION = [
    PaperText(
        "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale",
        "Quantization of large language models to 8-bit cuts memory while "
        "keeping inference quality.",
    ),
    PaperText(
        "GPTQ: Accurate Post-Training Quantization for Generative Transformers",
        "We quantize language model weights to 4 bits with a one-shot "
        "quantization method that keeps inference accurate.",
    ),
    PaperText(
        "QLoRA: Efficient Finetuning of Quantized LLMs",
        "QLoRA finetunes quantized language models with low-rank adapters, "
        "using 4-bit quantization to reduce memory.",
    ),
]

FEEDBACK = [
    PaperText(
        "Training Language Models to Follow Instructions with Human Feedback",
        "We fine-tune language models with reinforcement learning from human "
        "feedback, using a reward model trained on human preferences.",
    ),
    PaperText(
        "Deep Reinforcement Learning from Human Preferences",
        "Human feedback on pairs of trajectories trains a reward model that guides the agent.",
    ),
    PaperText(
        "Learning to Summarize from Human Feedback",
        "A reward model learned from human feedback improves summaries "
        "produced by language models.",
    ),
]


def _terms(label: str) -> list[str]:
    return label.split(" · ")


class TestContrast:
    def test_labels_name_what_sets_each_cluster_apart(self):
        labels = label_clusters({0: RETRIEVAL, 1: QUANTIZATION})

        assert "Retrieval" in _terms(labels[0])
        assert "Quantization" in _terms(labels[1])

    def test_words_shared_by_every_cluster_are_not_used(self):
        labels = label_clusters({0: RETRIEVAL, 1: QUANTIZATION, 2: FEEDBACK})

        for label in labels.values():
            lowered = label.lower()
            assert "language" not in lowered
            assert "models" not in lowered.split(" · ")

    def test_a_term_names_only_the_cluster_it_fits_best(self):
        syntax = [
            PaperText(
                "Attention Tracks Syntax",
                "Attention follows syntax. Syntax trees emerge in attention.",
            ),
            PaperText(
                "Syntax in Attention",
                "We probe attention for syntax and find syntax everywhere.",
            ),
            PaperText("Attention and Syntax Trees", "Attention recovers syntax trees."),
        ]
        long_context = [
            PaperText(
                "Attention for Long Sequences",
                "Attention over long sequences grows quadratically; we make "
                "attention over sequences linear.",
            ),
            PaperText("Sparse Attention", "Sparse attention handles long sequences."),
            PaperText("Linear Attention", "Linear attention scales to long sequences."),
        ]
        labels = label_clusters({0: syntax, 1: long_context, 2: QUANTIZATION})

        with_attention = [cid for cid, label in labels.items() if "Attention" in _terms(label)]
        assert len(with_attention) == 1

    def test_background_papers_sharpen_the_contrast_but_get_no_label(self):
        without = label_clusters({0: RETRIEVAL, 1: QUANTIZATION})
        noise = [
            PaperText("Passages Everywhere", "Passages, passages and more passages."),
            PaperText("On Passages", "A passage is a passage."),
        ]
        with_noise = label_clusters({0: RETRIEVAL, 1: QUANTIZATION}, background=noise)

        # A word the unclustered papers use a lot no longer leads the label
        assert _terms(without[0])[0] == "Passages"
        assert _terms(with_noise[0])[0] != "Passages"
        assert set(with_noise) == {0, 1}


class TestTermShape:
    def test_prefers_a_phrase_over_its_first_word(self):
        labels = label_clusters({0: RETRIEVAL, 1: QUANTIZATION, 2: FEEDBACK})

        assert "Human feedback" in _terms(labels[2])
        assert "Human" not in _terms(labels[2])

    def test_one_papers_phrase_does_not_replace_a_word_both_papers_use(self):
        cluster = [
            PaperText("Learned Retrieval", "We study learned retrieval."),
            PaperText("Retrieval Systems", "Retrieval indexes and retrieval evaluation."),
        ]
        labels = label_clusters({0: cluster, 1: QUANTIZATION})

        assert _terms(labels[0])[0] == "Retrieval"
        assert "Learned retrieval" not in _terms(labels[0])

    def test_a_word_both_papers_use_replaces_one_papers_phrase(self):
        cluster = [
            PaperText("Learned Retrieval", "Learned retrieval beats learned retrieval baselines."),
            PaperText("Indexing", "Retrieval needs an index."),
        ]
        labels = label_clusters({0: cluster, 1: QUANTIZATION})

        assert _terms(labels[0])[0] == "Retrieval"
        assert "Learned retrieval" not in _terms(labels[0])

    def test_merges_near_duplicate_words(self):
        interpretability = [
            PaperText(
                "Interpretability in the Wild",
                "We study interpretable circuits; interpretability methods explain the circuits.",
            ),
            PaperText(
                "Towards Interpretable Circuits",
                "Interpretability of circuits through interpretable features.",
            ),
            PaperText(
                "Circuits and Interpretability",
                "Interpretable circuits make interpretability concrete.",
            ),
        ]
        labels = label_clusters({0: interpretability, 1: QUANTIZATION})

        terms = [t.lower() for t in _terms(labels[0])]
        assert not ({"interpretability", "interpretable"} <= set(terms))

    def test_merges_spellings_with_and_without_a_hyphen(self):
        pretraining = [
            PaperText("Pre-training at Scale", "Pretraining on text; pre-training helps."),
            PaperText("Pretraining Objectives", "Pre-training objectives for pretraining."),
            PaperText("Better Pre-training", "Pretraining recipes and pre-training data."),
        ]
        labels = label_clusters({0: pretraining, 1: QUANTIZATION})

        terms = [t.lower().replace("-", "") for t in _terms(labels[0])]
        assert terms.count("pretraining") == 1

    def test_keeps_acronym_casing(self):
        bert = [
            PaperText(
                "BERT: Pre-training of Deep Bidirectional Transformers",
                "BERT learns bidirectional representations.",
            ),
            PaperText(
                "What Does BERT Look At?",
                "We analyse attention in BERT and its bidirectional layers.",
            ),
            PaperText(
                "A Primer in BERTology",
                "A survey of what BERT knows and how BERT represents syntax.",
            ),
        ]
        labels = label_clusters({0: bert, 1: QUANTIZATION})

        assert "BERT" in _terms(labels[0])

    def test_hyphenated_terms_survive_tokenisation(self):
        cot = [
            PaperText(
                "Chain-of-Thought Prompting Elicits Reasoning",
                "Chain-of-thought prompting improves reasoning.",
            ),
            PaperText(
                "Self-Consistency Improves Chain-of-Thought Reasoning",
                "Sampling several chain-of-thought paths improves reasoning.",
            ),
        ]
        labels = label_clusters({0: cot, 1: QUANTIZATION})

        assert any(term.startswith("Chain-of-thought") for term in _terms(labels[0]))

    def test_a_word_inside_a_hyphenated_term_is_a_duplicate(self):
        cot = [
            PaperText(
                "Chain-of-Thought Prompting",
                "Each thought in a chain-of-thought is a reasoning step. Thought helps.",
            ),
            PaperText(
                "Chain-of-Thought Reasoning",
                "A thought at a time: chain-of-thought reasoning. Thought matters.",
            ),
        ]
        labels = label_clusters({0: cot, 1: QUANTIZATION})

        assert "Thought" not in _terms(labels[0])

    def test_uses_at_most_three_terms(self):
        labels = label_clusters({0: RETRIEVAL, 1: QUANTIZATION, 2: FEEDBACK})

        assert all(1 <= len(_terms(label)) <= 3 for label in labels.values())


class TestRobustness:
    def test_a_word_one_paper_repeats_does_not_label_the_cluster(self):
        noisy = [
            *RETRIEVAL[:2],
            PaperText(
                RETRIEVAL[2].title,
                RETRIEVAL[2].abstract + " Zebra zebra zebra zebra zebra zebra.",
            ),
        ]
        labels = label_clusters({0: noisy, 1: QUANTIZATION})

        assert "zebra" not in labels[0].lower()

    def test_a_single_paper_cluster_still_gets_a_label(self):
        labels = label_clusters({0: RETRIEVAL[:1], 1: QUANTIZATION})

        assert labels[0] != FALLBACK_LABEL

    def test_a_cluster_with_no_usable_words_falls_back(self):
        empty = [PaperText("", ""), PaperText("The of and", "is was it")]
        labels = label_clusters({0: empty, 1: QUANTIZATION})

        assert labels[0] == FALLBACK_LABEL

    def test_no_clusters_gives_no_labels(self):
        assert label_clusters({}) == {}

    def test_output_does_not_depend_on_paper_order(self):
        forward = label_clusters({0: RETRIEVAL, 1: QUANTIZATION, 2: FEEDBACK})
        backward = label_clusters(
            {
                2: list(reversed(FEEDBACK)),
                1: list(reversed(QUANTIZATION)),
                0: list(reversed(RETRIEVAL)),
            }
        )

        assert forward == backward
