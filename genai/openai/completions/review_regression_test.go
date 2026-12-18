// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openai/openai-go/v3"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

func TestContentHandledDoesNotTreatDifferentShapesAsEquivalent(t *testing.T) {
	raw := `{"role":"assistant","content":"same","reasoning_content":"same"}`
	decoded := []*genai.Part{{Thought: true, Text: "same"}}

	if contentHandled(raw, decoded) {
		t.Fatal("reasoning-only decoder must not mark plain content as handled")
	}
}

func TestContentHandledRequiresAllParts(t *testing.T) {
	raw := `{"content":[{"type":"text","text":"same"},{"type":"text","text":"other"}]}`
	decoded := []*genai.Part{{Text: "same"}}

	if contentHandled(raw, decoded) {
		t.Fatal("partial decoding must not mark the full content as handled")
	}
}

func TestMistralStreamFragmentsProduceSingleFinalText(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w,
			"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"o\"},\"finish_reason\":null}]}\n\n"+
				"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"k\"},\"finish_reason\":null}]}\n\n"+
				"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n")
	}))
	defer srv.Close()

	m := New(Config{BaseURL: srv.URL, APIKey: "test-key", ModelName: "m", Dialect: Mistral})
	var final *model.LLMResponse
	for resp, err := range m.GenerateContent(context.Background(), &model.LLMRequest{
		Config:   &genai.GenerateContentConfig{},
		Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "hi"}}}},
	}, true) {
		if err != nil {
			t.Fatalf("GenerateContent: %v", err)
		}
		final = resp
	}
	if final == nil || final.Content == nil {
		t.Fatalf("missing final response")
	}
	if len(final.Content.Parts) != 1 {
		t.Fatalf("final response = %#v, want one part", final)
	}
	if final.Content.Parts[0].Thought || final.Content.Parts[0].Text != "ok" {
		t.Errorf("final part = %#v, want text ok", final.Content.Parts[0])
	}
}

func TestMistralStreamMixedChunksAndPlainText(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w,
			"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"reason\"}]}]},\"finish_reason\":null}]}\n\n"+
				"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n"+
				"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
				"data: [DONE]\n\n")
	}))
	defer srv.Close()

	m := New(Config{BaseURL: srv.URL, APIKey: "test-key", ModelName: "m", Dialect: Mistral})
	var final *model.LLMResponse
	for resp, err := range m.GenerateContent(context.Background(), &model.LLMRequest{
		Config:   &genai.GenerateContentConfig{},
		Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "hi"}}}},
	}, true) {
		if err != nil {
			t.Fatalf("GenerateContent: %v", err)
		}
		final = resp
	}
	if final == nil || final.Content == nil {
		t.Fatalf("missing final response")
	}
	if len(final.Content.Parts) != 2 {
		t.Fatalf("final parts = %d, want reasoning and text", len(final.Content.Parts))
	}
	if !final.Content.Parts[0].Thought || final.Content.Parts[0].Text != "reason" {
		t.Errorf("first part = %#v, want reasoning", final.Content.Parts[0])
	}
	if final.Content.Parts[1].Thought || final.Content.Parts[1].Text != "ok" {
		t.Errorf("second part = %#v, want text ok", final.Content.Parts[1])
	}
}

func TestTextDialectNonStreamingKeepsReasoningAndText(t *testing.T) {
	raw := `{"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"answer","reasoning_content":"think"}}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`
	var resp openai.ChatCompletion
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}

	m := New(Config{ModelName: "m", Dialect: NewTextDialect()})
	got, err := m.convertResponse(&resp)
	if err != nil {
		t.Fatalf("convertResponse: %v", err)
	}
	if len(got.Content.Parts) != 2 {
		t.Fatalf("parts = %#v, want reasoning and answer", got.Content.Parts)
	}
	if !got.Content.Parts[0].Thought || got.Content.Parts[0].Text != "think" {
		t.Errorf("first part = %#v, want reasoning", got.Content.Parts[0])
	}
	if got.Content.Parts[1].Thought || got.Content.Parts[1].Text != "answer" {
		t.Errorf("second part = %#v, want answer", got.Content.Parts[1])
	}
}

func TestBuildAssistantMessageDoesNotConsumeCallerContentExtra(t *testing.T) {
	extra := map[string]any{"content": "caller-value"}
	msg := buildAssistantMessage([]string{"answer"}, nil, extra)

	if got := msg.OfAssistant.Content.OfString.Value; got != "answer" {
		t.Errorf("content = %q, want answer", got)
	}
	if got := msg.OfAssistant.ExtraFields()["content"]; got != "caller-value" {
		t.Errorf("extra content = %#v, want caller-value", got)
	}
}

func TestMistralAccumulatorConcatenatesFragmentedContent(t *testing.T) {
	acc := Mistral.NewAccumulator()
	acc.AddDelta([]*genai.Part{{Text: "o"}})
	acc.AddDelta([]*genai.Part{{Text: "k"}})

	parts := acc.Parts()
	if len(parts) != 1 || parts[0].Text != "ok" {
		t.Fatalf("parts = %#v, want concatenated text ok", parts)
	}
}
