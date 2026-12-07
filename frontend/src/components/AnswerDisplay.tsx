"use client";

import { Children, type ReactNode } from "react";
import Markdown, { type Components } from "react-markdown";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { ExportButton } from "@/components/ExportButton";
import type { Citation } from "@/api/model";

interface AnswerDisplayProps {
  queryId?: string;
  /** Capability token issued with the query; enables export when present */
  shareToken?: string;
  question: string;
  answer: string;
  citations: Citation[];
  onCitationClick?: (chunkId: string) => void;
}

/** Inline citation markers like [1], kept as separate parts by split(). */
const CITATION_MARKER = /(\[\d+\])/g;
const IS_CITATION_MARKER = /^\[(\d+)\]$/;

/**
 * Markdown the answer may use. Anything else (links, images, raw HTML) is
 * reduced to its text: the answer only ever cites retrieved chunks.
 */
const ALLOWED_ELEMENTS = [
  "p",
  "h1",
  "h2",
  "h3",
  "h4",
  "strong",
  "em",
  "ul",
  "ol",
  "li",
  "code",
  "blockquote",
  "br",
];

export function AnswerDisplay({
  queryId,
  shareToken,
  question,
  answer,
  citations,
  onCitationClick,
}: AnswerDisplayProps) {
  const renderMarker = (marker: string, key: string) => {
    const index = Number(marker.match(IS_CITATION_MARKER)?.[1]) - 1;
    const citation = citations[index];
    if (!citation) return marker;
    return (
      <Badge
        key={key}
        variant="secondary"
        className="hover:bg-primary hover:text-primary-foreground mx-0.5 cursor-pointer"
        onClick={() => {
          if (onCitationClick && citation.chunk_ids[0]) {
            onCitationClick(citation.chunk_ids[0]);
          }
        }}
      >
        {marker}
      </Badge>
    );
  };

  // Turn [n] markers in an element's text into clickable citation badges.
  // Nested elements (bold inside a paragraph) get their own pass.
  const withCitations = (children: ReactNode) =>
    Children.map(children, (child, i) =>
      typeof child === "string"
        ? child
            .split(CITATION_MARKER)
            .map((part, j) =>
              IS_CITATION_MARKER.test(part)
                ? renderMarker(part, `${i}-${j}`)
                : part
            )
        : child
    );

  const heading = ({ children }: { children?: ReactNode }) => (
    <p className="mt-4 mb-2 font-semibold first:mt-0">
      {withCitations(children)}
    </p>
  );

  const components: Components = {
    p: ({ children }) => (
      <p className="mb-3 last:mb-0">{withCitations(children)}</p>
    ),
    h1: heading,
    h2: heading,
    h3: heading,
    h4: heading,
    strong: ({ children }) => (
      <strong className="font-semibold">{withCitations(children)}</strong>
    ),
    em: ({ children }) => <em>{withCitations(children)}</em>,
    ul: ({ children }) => (
      <ul className="mb-3 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>
    ),
    ol: ({ children }) => (
      <ol className="mb-3 list-decimal space-y-1 pl-5 last:mb-0">{children}</ol>
    ),
    li: ({ children }) => <li>{withCitations(children)}</li>,
    blockquote: ({ children }) => (
      <blockquote className="text-muted-foreground mb-3 border-l-2 pl-3">
        {children}
      </blockquote>
    ),
    code: ({ children }) => (
      <code className="bg-muted rounded px-1 font-mono text-xs">
        {children}
      </code>
    ),
  };

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="text-lg">Answer</CardTitle>
          {queryId && shareToken && (
            <ExportButton queryId={queryId} shareToken={shareToken} />
          )}
        </div>
        <p className="text-muted-foreground text-sm">{question}</p>
      </CardHeader>
      <CardContent>
        <div data-testid="answer-body" className="text-sm leading-relaxed">
          <Markdown
            allowedElements={ALLOWED_ELEMENTS}
            unwrapDisallowed
            skipHtml
            components={components}
          >
            {answer}
          </Markdown>
        </div>
      </CardContent>
    </Card>
  );
}
