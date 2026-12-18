// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"encoding/json"

	"google.golang.org/genai"
)

// ReasoningEgressMode selects the wire shape used to send thought Parts back
// to the provider as conversation history. Without reasoning to send there
// is nothing to shape, so the mode changes nothing.
type ReasoningEgressMode string

const (
	// ReasoningEgressNative sends the reasoning in the fields the dialect's
	// encoder chooses, attached to the assistant message next to content and
	// tool_calls. The strict thinking providers check for the field itself,
	// so this is the zero value; a dialect without an encoder degrades to
	// think tags, so the trace survives instead of being dropped.
	ReasoningEgressNative ReasoningEgressMode = "native"
	// ReasoningEgressThinkTags folds the reasoning into the assistant
	// message's content inside a <think> block and sends no extra field.
	// For backends that validate messages against a closed schema and
	// answer an unknown field with a 400.
	ReasoningEgressThinkTags ReasoningEgressMode = "think_tags"
	// ReasoningEgressOmit sends no reasoning in any shape. For backends
	// that discard reasoning history server-side, or callers who would
	// rather not spend the prompt tokens.
	ReasoningEgressOmit ReasoningEgressMode = "omit"
)

const reasoningContentChunksKey = "adk-utils.reasoning_content_chunks"

// ReasoningAccumulator rebuilds one streamed turn's parts from the
// Parts a ReasoningDecoder decoded off the deltas.
type ReasoningAccumulator interface {
	// AddDelta folds one delta's decoded Parts into the accumulated state.
	AddDelta(parts []*genai.Part)
	// Parts renders the accumulated parts in the order the model produced
	// them. Returns nil when nothing arrived.
	Parts() []*genai.Part
}

// probeRawJSON decodes the SDK's raw JSON envelope into a field map. Returns
// nil for an empty or unparseable envelope; callers treat that as "the field
// is not there". Chat Completions leaves provider fields untyped, so raw
// JSON is the only place they live.
func probeRawJSON(rawJSON string) map[string]json.RawMessage {
	if rawJSON == "" {
		return nil
	}
	var probe map[string]json.RawMessage
	if err := json.Unmarshal([]byte(rawJSON), &probe); err != nil {
		return nil
	}
	return probe
}

// probeString returns the first of fields present in probe as a non-empty
// string. The fields are tried in order.
func probeString(probe map[string]json.RawMessage, fields []string) string {
	for _, field := range fields {
		raw, ok := probe[field]
		if !ok {
			continue
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil && s != "" {
			return s
		}
	}
	return ""
}

type responseContentChunk struct {
	Type      string                `json:"type"`
	Text      string                `json:"text"`
	Thinking  []responseContentText `json:"thinking"`
	Signature string                `json:"signature"`
}

type responseContentText struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// decodeContentParts decodes a provider content string or content chunk array.
// The boolean reports whether the wire shape was understood.
func decodeContentParts(rawJSON string) ([]*genai.Part, bool) {
	probe := probeRawJSON(rawJSON)
	raw, ok := probe["content"]
	if !ok || len(raw) == 0 {
		return nil, true
	}

	var chunks []responseContentChunk
	if err := json.Unmarshal(raw, &chunks); err == nil {
		parts := make([]*genai.Part, 0, len(chunks))
		for _, chunk := range chunks {
			if chunk.Type == "" && chunk.Text == "" && len(chunk.Thinking) == 0 && chunk.Signature == "" {
				return nil, false
			}
			chunkType := chunk.Type
			if chunkType == "" {
				if len(chunk.Thinking) > 0 {
					chunkType = "thinking"
				} else {
					chunkType = "text"
				}
			}
			switch chunkType {
			case "text":
				if chunk.Text != "" {
					parts = append(parts, &genai.Part{Text: chunk.Text})
				}
			case "thinking":
				var text string
				for _, item := range chunk.Thinking {
					if item.Type != "" && item.Type != "text" {
						return nil, false
					}
					if item.Type == "" && item.Text == "" {
						return nil, false
					}
					text += item.Text
				}
				if text == "" && chunk.Signature == "" {
					continue
				}
				part := &genai.Part{Thought: true, Text: text}
				if chunk.Signature != "" {
					part.ThoughtSignature = []byte(chunk.Signature)
				}
				parts = append(parts, part)
			default:
				return nil, false
			}
		}
		return parts, true
	}

	var text string
	if err := json.Unmarshal(raw, &text); err != nil {
		return nil, false
	}
	if text == "" {
		return nil, true
	}
	return []*genai.Part{{Text: text}}, true
}

func consolidateTextParts(parts []*genai.Part) []*genai.Part {
	if len(parts) == 0 {
		return nil
	}
	consolidated := make([]*genai.Part, 0, len(parts))
	for _, part := range parts {
		if part == nil {
			continue
		}
		if len(consolidated) > 0 {
			last := consolidated[len(consolidated)-1]
			if !last.Thought && !part.Thought && len(last.ThoughtSignature) == 0 && len(part.ThoughtSignature) == 0 {
				last.Text += part.Text
				continue
			}
		}
		clone := *part
		consolidated = append(consolidated, &clone)
	}
	return consolidated
}

func contentHandled(rawJSON string, decoded []*genai.Part) bool {
	expected, ok := decodeContentParts(rawJSON)
	if !ok || len(expected) == 0 {
		return false
	}
	return containsContentParts(expected, decoded)
}

func containsContentParts(expected, decoded []*genai.Part) bool {
	next := 0
	for _, want := range expected {
		found := false
		for ; next < len(decoded); next++ {
			if sameContentPart(want, decoded[next]) {
				found = true
				next++
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func sameContentPart(want, got *genai.Part) bool {
	if want == nil || got == nil {
		return want == got
	}
	if want.Text != got.Text || want.Thought != got.Thought {
		return false
	}
	return len(want.ThoughtSignature) == 0 || string(want.ThoughtSignature) == string(got.ThoughtSignature)
}

// thoughtPart builds one thought Part carrying the given text.
func thoughtPart(text string) *genai.Part {
	return &genai.Part{Text: text, Thought: true}
}

// readableThoughtTexts returns the texts of the thought Parts that have one,
// in order.
func readableThoughtTexts(thoughts []*genai.Part) []string {
	texts := make([]string, 0, len(thoughts))
	for _, part := range thoughts {
		if part == nil || part.Text == "" {
			continue
		}
		texts = append(texts, part.Text)
	}
	return texts
}

// thoughtTextFor joins the readable texts of thought Parts in order,
// skipping the ones without text.
func thoughtTextFor(thoughts []*genai.Part) string {
	return joinTexts(readableThoughtTexts(thoughts))
}
