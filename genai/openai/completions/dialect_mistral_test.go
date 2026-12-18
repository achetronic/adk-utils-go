// SPDX-FileCopyrightText: 2026 Alby Hernández <hola@achetronic.com>
// SPDX-License-Identifier: Apache-2.0

package completions

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openai/openai-go/v3"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

func TestMistralConvertResponseContentChunks(t *testing.T) {
	raw := `{"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"reason"}],"signature":"sig"},{"type":"text","text":"ok"}]}}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`
	var resp openai.ChatCompletion
	if err := json.Unmarshal([]byte(raw), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}

	m := New(Config{ModelName: "m", Dialect: Mistral})
	got, err := m.convertResponse(&resp)
	if err != nil {
		t.Fatalf("convertResponse: %v", err)
	}
	if len(got.Content.Parts) != 2 {
		t.Fatalf("parts = %d, want 2: %#v", len(got.Content.Parts), got.Content.Parts)
	}
	first := got.Content.Parts[0]
	if !first.Thought || first.Text != "reason" || string(first.ThoughtSignature) != "sig" {
		t.Errorf("first part = %#v, want reasoning with signature", first)
	}
	second := got.Content.Parts[1]
	if second.Thought || second.Text != "ok" {
		t.Errorf("second part = %#v, want text ok", second)
	}
}

func TestMistralDecodeContentPlainString(t *testing.T) {
	parts := Mistral.DecodeMessage(`{"content":"plain"}`)
	if len(parts) != 1 || parts[0].Thought || parts[0].Text != "plain" {
		t.Fatalf("parts = %#v, want one plain text part", parts)
	}
}

func TestMistralNormalizeToolID(t *testing.T) {
	m := New(Config{ModelName: "m", Dialect: Mistral})

	valid := "abc123456"
	if got := m.normalizeToolCallID(valid); got != valid {
		t.Errorf("valid ID = %q, want unchanged", got)
	}
	invalid := "abc-12345"
	if got := m.normalizeToolCallID(invalid); got == invalid || len(got) != 9 {
		t.Errorf("invalid ID = %q, want a different 9-character ID", got)
	}
	long := "call_abc-123_xyz"
	wire := m.normalizeToolCallID(long)
	if got := m.denormalizeToolCallID(wire); got != long {
		t.Errorf("denormalize = %q, want %q", got, long)
	}
}

func TestMistralPlainStringResponses(t *testing.T) {
	t.Run("non-streaming", func(t *testing.T) {
		raw := `{"id":"x","object":"chat.completion","created":0,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
		var resp openai.ChatCompletion
		if err := json.Unmarshal([]byte(raw), &resp); err != nil {
			t.Fatalf("unmarshal response: %v", err)
		}
		m := New(Config{ModelName: "m", Dialect: Mistral})
		got, err := m.convertResponse(&resp)
		if err != nil {
			t.Fatalf("convertResponse: %v", err)
		}
		if len(got.Content.Parts) != 1 || got.Content.Parts[0].Thought || got.Content.Parts[0].Text != "ok" {
			t.Fatalf("parts = %#v, want one text part ok", got.Content.Parts)
		}
	})

	t.Run("streaming", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			io.WriteString(w,
				"data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n"+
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
	})
}

func TestMistralWireReasoningAndToolIDs(t *testing.T) {
	body := captureBody(t, &model.LLMRequest{
		Config: &genai.GenerateContentConfig{},
		Contents: []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{
				{Thought: true, Text: "reason", ThoughtSignature: []byte("sig")},
				{Text: "ok"},
				{FunctionCall: &genai.FunctionCall{ID: "call_abc-123_xyz", Name: "say_ok", Args: map[string]any{}}},
			}},
			{Role: genai.RoleUser, Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: "call_abc-123_xyz", Response: map[string]any{"result": "ok"}}},
			}},
		},
	}, Mistral)

	assistant := messageOfRole(t, body, "assistant")
	content, ok := assistant["content"].([]any)
	if !ok || len(content) != 2 {
		t.Fatalf("assistant content = %#v, want two chunks", assistant["content"])
	}
	thinking, ok := content[0].(map[string]any)
	if !ok || thinking["type"] != "thinking" {
		t.Fatalf("first chunk = %#v, want thinking", content[0])
	}
	items, ok := thinking["thinking"].([]any)
	if !ok || len(items) != 1 || items[0].(map[string]any)["text"] != "reason" {
		t.Fatalf("thinking items = %#v, want reason", thinking["thinking"])
	}
	if thinking["signature"] != "sig" {
		t.Errorf("thinking signature = %#v, want sig", thinking["signature"])
	}
	text, ok := content[1].(map[string]any)
	if !ok || text["type"] != "text" || text["text"] != "ok" {
		t.Fatalf("second chunk = %#v, want text ok", content[1])
	}
	if _, exists := assistant["reasoning_content"]; exists {
		t.Fatalf("reasoning_content leaked into request: %#v", assistant)
	}

	calls, ok := assistant["tool_calls"].([]any)
	if !ok || len(calls) != 1 {
		t.Fatalf("tool calls = %#v, want one", assistant["tool_calls"])
	}
	call, ok := calls[0].(map[string]any)
	if !ok {
		t.Fatalf("tool call = %#v, want object", calls[0])
	}
	wireID, _ := call["id"].(string)
	if len(wireID) != 9 {
		t.Fatalf("wire tool ID = %q, want 9 characters", wireID)
	}
	tool := messageOfRole(t, body, "tool")
	if tool["tool_call_id"] != wireID {
		t.Errorf("tool_call_id = %v, want %q", tool["tool_call_id"], wireID)
	}
}

func TestMistralGenerateStreamContentChunks(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		chunk := func(content string) string {
			return fmt.Sprintf(`data: {"id":"x","object":"chat.completion.chunk","created":0,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":%s},"finish_reason":null}]}`+"\n\n", content)
		}
		io.WriteString(w,
			chunk(`[{"type":"thinking","thinking":[{"type":"text","text":"reason"}]}]`)+
				chunk(`[{"type":"text","text":"ok"}]`)+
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
		t.Fatalf("final parts = %d, want 2: %#v", len(final.Content.Parts), final.Content.Parts)
	}
	if !final.Content.Parts[0].Thought || final.Content.Parts[0].Text != "reason" {
		t.Errorf("first final part = %#v, want reasoning", final.Content.Parts[0])
	}
	if final.Content.Parts[1].Thought || final.Content.Parts[1].Text != "ok" {
		t.Errorf("second final part = %#v, want text ok", final.Content.Parts[1])
	}
}
