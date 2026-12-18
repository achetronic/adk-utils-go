// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"crypto/sha256"
	"encoding/hex"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/shared"
	"google.golang.org/genai"
)

// Mistral is the dialect for Mistral AI models.
var Mistral MistralDialect

// MistralDialect adapts Mistral's content chunks, reasoning and tool IDs.
type MistralDialect struct{}

func (MistralDialect) Name() string { return "mistral" }

func (MistralDialect) NormalizeToolID(id string) string {
	if isMistralToolID(id) {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	return hex.EncodeToString(sum[:])[:9]
}

func isMistralToolID(id string) bool {
	if len(id) != 9 {
		return false
	}
	for _, r := range id {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			continue
		}
		return false
	}
	return true
}

func (MistralDialect) EncodeReasoning(thoughts []*genai.Part) map[string]any {
	chunks := make([]map[string]any, 0, len(thoughts))
	for _, thought := range thoughts {
		if thought == nil {
			continue
		}
		chunk := map[string]any{
			"type": "thinking",
			"thinking": []map[string]any{
				{"type": "text", "text": thought.Text},
			},
		}
		if len(thought.ThoughtSignature) > 0 {
			chunk["signature"] = string(thought.ThoughtSignature)
		}
		chunks = append(chunks, chunk)
	}
	if len(chunks) == 0 {
		return nil
	}
	return map[string]any{reasoningContentChunksKey: chunks}
}

func (MistralDialect) ApplyThinkingLevel(params *openai.ChatCompletionNewParams, level genai.ThinkingLevel) {
	effort := "medium"
	switch level {
	case genai.ThinkingLevelMinimal:
		effort = "minimal"
	case genai.ThinkingLevelLow:
		effort = "low"
	case genai.ThinkingLevelMedium:
		effort = "medium"
	case genai.ThinkingLevelHigh:
		effort = "high"
	case genai.ThinkingLevelXhigh:
		effort = "xhigh"
	}
	params.ReasoningEffort = shared.ReasoningEffort(effort)
}

func (d MistralDialect) decodeContent(rawJSON string) []*genai.Part {
	parts, _ := decodeContentParts(rawJSON)
	return parts
}

func (d MistralDialect) DecodeMessage(rawJSON string) []*genai.Part {
	return d.decodeContent(rawJSON)
}

func (d MistralDialect) DecodeDelta(rawJSON string) []*genai.Part {
	return d.decodeContent(rawJSON)
}

func (MistralDialect) NewAccumulator() ReasoningAccumulator {
	return &mistralReasoningAccumulator{}
}

type mistralReasoningAccumulator struct {
	parts []*genai.Part
}

func (a *mistralReasoningAccumulator) AddDelta(parts []*genai.Part) {
	for _, part := range parts {
		if part == nil {
			continue
		}
		if len(a.parts) > 0 {
			last := a.parts[len(a.parts)-1]
			if last.Thought == part.Thought && string(last.ThoughtSignature) == string(part.ThoughtSignature) {
				last.Text += part.Text
				continue
			}
		}
		clone := *part
		a.parts = append(a.parts, &clone)
	}
}

func (a *mistralReasoningAccumulator) Parts() []*genai.Part {
	return a.parts
}
