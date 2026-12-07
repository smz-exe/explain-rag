/** What the page says about itself to a first-time visitor. */
export const site = {
  name: "ExplainRAG",
  tagline:
    "Ask about ML papers on arXiv. Answers cite their sources, and each claim is checked against them.",
  repoUrl: "https://github.com/smz-exe/explain-rag",
} as const;

/**
 * Questions a visitor can ask in one click. Each one draws on a different
 * cluster of the seed corpus, so the answer cites several papers.
 */
export const exampleQuestions = [
  "How does retrieval augmentation help language models?",
  "What do sparse autoencoders reveal about model internals?",
  "Why does chain-of-thought prompting improve reasoning?",
] as const;
