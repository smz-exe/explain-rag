"use client";

import { useState, useRef, useImperativeHandle, forwardRef } from "react";
import { Button } from "@/components/ui/button";
import { Loader2 } from "lucide-react";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";

interface QueryInputProps {
  onSubmit: (query: {
    question: string;
    top_k: number;
    enable_reranking: boolean;
  }) => void;
  isLoading?: boolean;
  /** Prefilled question text */
  defaultQuestion?: string;
  /** Questions offered as one-click buttons; none are shown when empty */
  examples?: readonly string[];
}

export interface QueryInputHandle {
  focus: () => void;
}

export const QueryInput = forwardRef<QueryInputHandle, QueryInputProps>(
  function QueryInput(
    { onSubmit, isLoading = false, defaultQuestion = "", examples = [] },
    ref
  ) {
    const [question, setQuestion] = useState(defaultQuestion);
    const [topK, setTopK] = useState(10);
    const [enableReranking, setEnableReranking] = useState(false);
    const [prevDefaultQuestion, setPrevDefaultQuestion] =
      useState(defaultQuestion);
    const textareaRef = useRef<HTMLTextAreaElement>(null);

    // Sync with defaultQuestion prop changes (React-recommended pattern)
    // https://react.dev/learn/you-might-not-need-an-effect#adjusting-some-state-when-a-prop-changes
    if (defaultQuestion && defaultQuestion !== prevDefaultQuestion) {
      setPrevDefaultQuestion(defaultQuestion);
      setQuestion(defaultQuestion);
    }

    // Expose focus method to parent
    useImperativeHandle(ref, () => ({
      focus: () => {
        textareaRef.current?.focus();
      },
    }));

    const ask = (text: string) => {
      onSubmit({
        question: text,
        top_k: topK,
        enable_reranking: enableReranking,
      });
    };

    const handleSubmit = (e: React.SyntheticEvent<HTMLFormElement>) => {
      e.preventDefault();
      if (question.trim()) {
        ask(question.trim());
      }
    };

    const askExample = (example: string) => {
      setQuestion(example);
      ask(example);
    };

    return (
      <form onSubmit={handleSubmit} className="space-y-4">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="question">Question</Label>
            <kbd className="text-atlas-text-secondary bg-atlas-background hidden rounded px-1.5 py-0.5 font-mono text-xs sm:inline-block">
              /
            </kbd>
          </div>
          <Textarea
            ref={textareaRef}
            id="question"
            name="question"
            placeholder="Ask a question about the ingested papers..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            rows={3}
            disabled={isLoading}
          />
        </div>

        <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div className="max-w-xs flex-1 space-y-2">
            <Label id="top-k-label">Top K: {topK}</Label>
            <Slider
              aria-labelledby="top-k-label"
              name="top-k"
              min={1}
              max={50}
              step={1}
              value={[topK]}
              onValueChange={([value]) => setTopK(value)}
              disabled={isLoading}
            />
          </div>

          <div className="flex items-center gap-2">
            <Switch
              id="reranking"
              name="reranking"
              checked={enableReranking}
              onCheckedChange={setEnableReranking}
              disabled={isLoading}
              aria-labelledby="reranking-label"
            />
            <Label id="reranking-label">Enable Reranking</Label>
          </div>

          <Button
            type="submit"
            disabled={isLoading || !question.trim()}
            className="w-full sm:w-auto"
          >
            {isLoading ? (
              <>
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Querying...
              </>
            ) : (
              "Ask"
            )}
          </Button>
        </div>

        {examples.length > 0 && (
          <div className="space-y-2">
            <p className="text-atlas-text-secondary text-xs">Or try one:</p>
            <div className="flex flex-col items-start gap-2">
              {examples.map((example) => (
                <Button
                  key={example}
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-auto py-1.5 text-left text-xs font-normal whitespace-normal"
                  disabled={isLoading}
                  onClick={() => askExample(example)}
                >
                  {example}
                </Button>
              ))}
            </div>
          </div>
        )}
      </form>
    );
  }
);
