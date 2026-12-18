// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/shared"
	"google.golang.org/adk/v2/model"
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
	texts := readableThoughtTexts(thoughts)
	if len(texts) == 0 {
		return nil
	}
	return map[string]any{"reasoning_content": joinTexts(texts)}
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

func (MistralDialect) DecodeContent(rawJSON string) []*genai.Part {
	var message struct {
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal([]byte(rawJSON), &message); err != nil || len(message.Content) == 0 {
		return nil
	}

	var chunks []mistralContentChunk
	if err := json.Unmarshal(message.Content, &chunks); err == nil {
		return mistralParts(chunks)
	}

	var text string
	if err := json.Unmarshal(message.Content, &text); err == nil && text != "" {
		return []*genai.Part{{Text: text}}
	}
	return nil
}

type mistralContentChunk struct {
	Type      string             `json:"type"`
	Text      string             `json:"text"`
	Thinking  []mistralTextChunk `json:"thinking"`
	Signature string             `json:"signature"`
}

type mistralTextChunk struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

func mistralParts(chunks []mistralContentChunk) []*genai.Part {
	var parts []*genai.Part
	for _, chunk := range chunks {
		switch chunk.Type {
		case "text":
			if chunk.Text != "" {
				parts = append(parts, &genai.Part{Text: chunk.Text})
			}
		case "thinking":
			var text string
			for _, item := range chunk.Thinking {
				if item.Type == "text" || item.Type == "" {
					text += item.Text
				}
			}
			if text == "" && chunk.Signature == "" {
				continue
			}
			part := &genai.Part{Thought: true, Text: text}
			if chunk.Signature != "" {
				part.ThoughtSignature = []byte(chunk.Signature)
			}
			parts = append(parts, part)
		}
	}
	return parts
}

func (MistralDialect) AdjustParams(params *openai.ChatCompletionNewParams, _ *model.LLMRequest, _ bool) {
	for i := range params.Messages {
		assistant := params.Messages[i].OfAssistant
		if assistant == nil {
			continue
		}
		extras := assistant.ExtraFields()
		reasoning, ok := extras["reasoning_content"].(string)
		if !ok || reasoning == "" {
			continue
		}

		hasString := !param.IsOmitted(assistant.Content.OfString)
		if !hasString && len(assistant.Content.OfArrayOfContentParts) > 0 {
			continue
		}
		parts := []openai.ChatCompletionAssistantMessageParamContentArrayOfContentPartUnion{
			mistralContentPart(map[string]any{
				"type": "thinking",
				"thinking": []map[string]any{
					{"type": "text", "text": reasoning},
				},
			}),
		}
		if hasString && assistant.Content.OfString.Value != "" {
			parts = append(parts, mistralContentPart(map[string]any{
				"type": "text",
				"text": assistant.Content.OfString.Value,
			}))
		}

		assistant.Content.OfString = param.Opt[string]{}
		assistant.Content.OfArrayOfContentParts = parts
		delete(extras, "reasoning_content")
		assistant.SetExtraFields(extras)
	}
}

func mistralContentPart(value any) openai.ChatCompletionAssistantMessageParamContentArrayOfContentPartUnion {
	return param.Override[openai.ChatCompletionAssistantMessageParamContentArrayOfContentPartUnion](value)
}
